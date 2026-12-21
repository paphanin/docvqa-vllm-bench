"""Record the disposition of the installed automatic kernel after interrupted builds."""
import subprocess
import sys
from pathlib import Path

from bench.files import file_hash, write

if __name__=="__main__":
    c=Path(sys.argv[1]).resolve()
    cache=Path.home()/".cache/flashinfer/0.7.3/120f/cached_ops/fp4_gemm_cutlass_sm120"
    roots=[Path.home()/".cache/flashinfer",Path.home()/".venvs"]
    proc=subprocess.run(["find",*map(str,roots),"-iname","*fp4_gemm_cutlass_sm120*.so","-print"],text=True,capture_output=True)
    assert proc.returncode==0
    files=sorted(cache.glob("*.o"))
    write(c/"startup-recovery/final-local-artifacts.json",{"existing_matching_shared_objects":proc.stdout.splitlines(),
          "searched_roots":list(map(str,roots)),"cache":str(cache),"compiled_objects":[{"name":p.name,"bytes":p.stat().st_size} for p in files],
          "ninja_recipe_sha256":file_hash(cache/"build.ninja"),"native_build_result_exists":(c/"startup-recovery/result.json").is_file(),
          "current_gpu":subprocess.run(["/usr/lib/wsl/lib/nvidia-smi","--query-compute-apps=pid,process_name,used_memory",
                                        "--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.strip()})
