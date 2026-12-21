"""Archive checks and first-startup deadline evidence. These operations do not serve requests."""
import importlib.metadata as md
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from bench.files import ART, ROOT, atomic, file_hash, read, rel, write
from nvfp4.plan import inventory

OLD = ART/"nvfp4/20261125T073028Z-fcedb321a1"


def preservation(c, final):
    if final or not (c/"preservation-before.json").is_file():
        inventory(c, final)
    archive = {rel(p):file_hash(p) for p in sorted(OLD.rglob("*")) if p.is_file()}
    baseline = read(OLD/"preservation-before.json")
    prior = read(c/"preservation-before.json")
    assert baseline == prior
    v = read(OLD/"verification.json")
    derived = {rel(OLD/k):h for k,h in read(OLD/"regeneration-check.json")["sha256"].items()}
    proven = {**read(OLD/"run-evidence-sha256.json"), **derived,
              rel(OLD/"REPORT.md"):v["report_sha256"], rel(OLD/"plan.json"):v["plan_sha256"]}
    assert all(archive[k]==h for k,h in proven.items())
    if final:
        assert archive == read(c/"previous-nvfp4-sha256.json")
        write(c/"archive-verification.json", {"passed":True,"other_protected_files":len(baseline),
              "previous_nvfp4_all_files":len(archive),"previous_nvfp4_already_sealed_files":len(proven),
              "old_plan_and_report_match":True,"original_encoder_first_pair_preserved":True})
    else:
        assert not (c/"previous-nvfp4-sha256.json").exists()
        write(c/"previous-nvfp4-sha256.json",archive)


def timeout(c):
    d = c/"startup-audit"
    lib = Path(md.distribution("vllm").locate_file(""))
    # Copy numbered original snippets so the logic remains reviewable offline.
    snippets = {"vllm/envs.py":[(860,868)],"vllm/v1/engine/core_client.py":[(709,750),(784,806),(815,832),(2055,2074)],
        "vllm/v1/engine/utils.py":[(40,47),(335,358),(1384,1402),(1421,1478),(1502,1557)],
        "vllm/v1/engine/core.py":[(117,126),(1366,1412),(1536,1603)],
        "vllm/model_executor/utils.py":[(288,301)],
        "vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py":[(51,64),(95,106)],
        "vllm/model_executor/kernels/linear/nvfp4/flashinfer.py":[(188,196),(216,265)],
        "bench/server.py":[(112,153),(166,225)],"nvfp4/worker.py":[(32,53)],
        "flashinfer_jit_cache/__init__.py":[(25,35),(95,127)]}
    files = {}
    for name, ranges in snippets.items():
        path = (ROOT if name.startswith(("bench/","nvfp4/")) else lib)/name
        data = path.read_text().splitlines()
        snippet = "\n\n".join("\n".join(f"{i:4}  {data[i-1]}" for i in range(lo,min(hi,len(data))+1)) for lo,hi in ranges)
        atomic(d/(name+".txt"),(snippet+"\n").encode())
        files[name] = {"source":str(path),"sha256":file_hash(path),"original_line_ranges":ranges}
    old_path = OLD/"runs/02-N1-off-fcedb321a1"
    old_log = old_path/"server.log"
    # splitlines() normalizes terminal carriage returns as well as newlines, as in the archived blocker analysis.
    lines = old_log.read_text(errors="replace").splitlines()
    events = {k:[{"line":i,"text":line} for i,line in enumerate(lines,1) if rex.search(line)][:3] for k,rex in (
        ("first_api",re.compile("version 0.34.0")),("mm_warm",re.compile("Multi-modal warmup completed")),
        ("backend",re.compile("Using FlashInferCutlassNvFp4LinearKernel")),("first_use",re.compile("Building JIT module fp4_gemm_cutlass_sm120")),
        ("signal",re.compile("trigger received signal=SIGTERM")),("engine_failure",re.compile("EngineCore failed to start")),
        ("native_build_interrupted",re.compile("ninja: build stopped")),("ready_timeout_error",re.compile("Timed out waiting for engine core processes")),
        ("harness_timeout_error",re.compile("server startup exceeded 1200")))}
    old_hash = read(OLD/"blocker.json")["initial_log_sha256"]
    assert file_hash(old_log)==old_hash
    effective = subprocess.check_output([sys.executable,"-c","from vllm import envs; print(envs.VLLM_ENGINE_READY_TIMEOUT_S)"],
                      text=True,env={k:v for k,v in os.environ.items() if not k.startswith("VLLM_")}).strip()
    assert effective == "600"
    write(d/"deadlines.json",{"installed_vllm":md.version("vllm"),"harness_strips_parent_VLLM_variables":True,
          "effective_engine_ready_timeout_seconds":int(effective),"engine_initial_hello_reply_timeout_seconds":300,
          "local_startup_handshake_poll_interval_seconds":10,"local_startup_handshake_total_deadline_seconds":None,
          "harness_health_deadline_seconds":1200,"health_request_timeout_seconds":3,"health_retry_sleep_seconds":0.5,
          "harness_cleanup":"Owned process group SIGTERM, up to 30 seconds, then SIGKILL if still owned, then wait up to 15 seconds.",
          "signal_wall_time":"2026-11-25T14:52:34+07:00","seconds_since_first_api_banner_approx":660,
          "last_pre_popen_launch_record_mtime_epoch_s":(old_path/"launch.json").stat().st_mtime,
          "seconds_since_last_pre_popen_launch_record_approx":round(datetime.fromisoformat("2026-11-25T14:52:34+07:00").timestamp()-(old_path/"launch.json").stat().st_mtime,3),
          "seconds_since_target_build_start_approx":617.807,"old_log":rel(old_log),"old_log_sha256":old_hash,
          "events":events,"source":files,
          "missing_parent_exit_records":[name for name in ("startup.json","cleanup.json","outcome.json") if not (old_path/name).exists()],
          "finding":"The local launch context waits for EngineCore initialization and READY before the subsequent 600-second input-socket poll. EngineCore was inside JIT on its initialization stack. The 1200-second harness deadline exceeds the ~11-minute observed launch interval. Neither timeout is evidenced as the cause. The earlier 5-minute HELLO reply wait precedes model loading. Signal sender and trigger remain unresolved.",
          "guest_journal":rel(OLD/"startup-recovery/guest-shutdown-journal.txt"),
          "guest_limit":"The retained guest journal labels OOM records around the signal, and repeats the same PIDs at later times. It provides neither a SIGTERM sender nor a proven causal chain."})
    shim = md.distribution("flashinfer-jit-cache-sm120f")
    eps = [{"group":e.group,"name":e.name,"value":e.value} for e in shim.entry_points]
    sp = importlib.util.find_spec("flashinfer_jit_cache.providers.sm120f")
    check = subprocess.run([sys.executable,"-m","pip","check"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    atomic(c/"packages/pip-check.txt",check.stdout.encode())
    write(c/"packages/discovery.json", {"provider_distribution":shim.metadata["Name"],"entry_points":eps,
          "real_provider_import":"flashinfer_jit_cache.providers.sm120f","origin":sp.origin,
          "shim_requires_dist":md.requires("flashinfer-jit-cache"),"pip_check_exit":check.returncode,
          "single_target":"Only the SM120f provider and its matching shim were installed, without dependency resolution. The shim enumerates installed entry points. Its metapackage declares providers for other architectures; pip check lists their absence. Other providers and flashinfer-cubin were unnecessary for the observed target."})


if __name__ == "__main__":
    c = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "deadlines":
        timeout(c)
    else:
        preservation(c,sys.argv[2]=="verify")
