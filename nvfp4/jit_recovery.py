"""Build the already-selected kernel with bounded host resources after an interrupted cold startup."""
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from bench.files import file_hash, read, write


def build(c, resume=False, jobs=2):
    first=c/"runs"/read(c/"plan.json")["jobs"][1]["id"]
    log=(first/"server.log").read_text(errors="replace")
    assert "trigger received signal=SIGTERM" in log and "fp4_gemm_cutlass_sm120" in log and not (first/"startup.json").exists()
    p=c/"startup-recovery"
    if resume:
        assert (p/"original-attempt.json").is_file() and not (p/"result.json").exists()
    p.mkdir(exist_ok=resume)
    kernel=subprocess.run(["dmesg"],capture_output=True,text=True,errors="replace")
    label=f"resumed-j{jobs}" if resume else "first"
    event_path=p/("kernel-events-"+label+".txt" if resume else "kernel-events.txt")
    event_path.write_text(kernel.stderr+"\n"+"\n".join(line for line in kernel.stdout.splitlines() if re.search(
        r"oom-kill|out of memory|killed process|oom_reaper|blocked for more",line,re.I))+"\n")
    old=Path.home()/".cache/flashinfer/0.7.3/120f/cached_ops/fp4_gemm_cutlass_sm120/build.ninja"
    if not resume:
        shutil.copyfile(old,p/"original-build.ninja")
    write(p/("attempt-"+label+".json" if resume else "original-attempt.json"),{"run":first.name,"last_stage":"native first-use JIT before readiness",
          "source_log_sha256":file_hash(first/"server.log"),"retained":True,"warmups":0,"measured_requests":0,
          "observed":"engine received SIGTERM and Ninja was interrupted; Ubuntu reported stopped while docker-desktop remained running",
          "cause_of_signal":"unknown","guest_free_after_reopening":subprocess.check_output(["free","-m"],text=True),
          "generated_build_sha256":file_hash(old),"active_build_edges":sum(l.startswith("build ") for l in old.read_text().splitlines())})
    from flashinfer.gemm.gemm_base import gen_gemm_sm120_module_cutlass_fp4
    os.environ["MAX_JOBS"]=str(jobs)
    stopped=threading.Event()
    def monitor():
        with (p/("compiler-"+label+".csv")).open("x",buffering=1) as f:
            f.write("perf_counter_ns,wall_ns,available_KiB,swap_free_KiB,cuda_objects\n")
            while True:
                mem={k:int(v.split()[0]) for k,v in (line.split(":",1) for line in Path("/proc/meminfo").read_text().splitlines())}
                f.write(f"{time.perf_counter_ns()},{time.time_ns()},{mem['MemAvailable']},{mem['SwapFree']},{len(list(old.parent.glob('*.o')))}\n")
                if stopped.wait(5):
                    break
    thread=threading.Thread(target=monitor,daemon=True)
    thread.start()
    start=time.perf_counter_ns()
    try:
        spec=gen_gemm_sm120_module_cutlass_fp4()
        print(f"Building {spec.name} from the installed package with {jobs} Ninja job(s)",flush=True)
        module=spec.build_and_load()
        elapsed=(time.perf_counter_ns()-start)/1e9
        write(p/"result.json",{"passed":True,"seconds":elapsed,"max_jobs":jobs,"kernel":spec.name,
              "module":str(type(module)),"recipe_after_sha256":file_hash(old),
              "artifacts":{f.name:{"bytes":f.stat().st_size,"sha256":file_hash(f)} for f in old.parent.glob("*.so")}})
        print(f"Native module loaded after {elapsed:.3f}s",flush=True)
    except BaseException as e:
        write(p/"result.json",{"passed":False,"seconds":(time.perf_counter_ns()-start)/1e9,"error":repr(e),"traceback":traceback.format_exc()})
        raise
    finally:
        stopped.set()
        thread.join()


if __name__=="__main__":
    build(Path(sys.argv[1]).resolve(),"resume" in sys.argv[2:],1 if "serial" in sys.argv[2:] else 2)
