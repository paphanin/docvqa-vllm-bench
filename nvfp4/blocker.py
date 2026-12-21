"""Record an unmeasured native startup separately from a scored serving outcome."""
import csv
import json
import re
import sys
from pathlib import Path

from bench.files import file_hash, read, write
from .plan import checked


def diff(a,b,prefix=""):
    if isinstance(a,dict) and isinstance(b,dict):
        result={}
        for key in sorted(a.keys()|b.keys()):
            result.update(diff(a.get(key,"<absent>"),b.get(key,"<absent>"),prefix+"."+key if prefix else key))
        return result
    return {prefix:{"Q1":a,"N1":b}} if a!=b else {}


def close(c):
    plan=checked(c)
    q,n=[c/"runs"/j["id"] for j in plan["jobs"][:2]]
    local=read(c/"startup-recovery/final-local-artifacts.json")
    assert not local["existing_matching_shared_objects"] and not (c/"freeze.json").exists()
    assert not (n/"startup.json").exists() and not (n/"measured").exists()
    assert sorted(p.name for p in (c/"runs").iterdir())==[q.name,n.name]
    raw=(n/"server.log").read_text(errors="replace")
    lines=raw.splitlines()
    retained={k:[{"line":i,"text":line} for i,line in enumerate(lines,1) if needle in line][:3] for k,needle in
              {"selected_backend":"Using FlashInferCutlassNvFp4LinearKernel","model_load":"Model loading took",
               "jit_start":"Building JIT module fp4_gemm_cutlass_sm120","sigterm":"signal=SIGTERM","native_failure":"EngineCore failed to start",
               "ninja":"ninja: build stopped: interrupted by user","weight_scale_warning":"the weight global scale is different",
               "input_scale_warning":"the input global scale is different"}.items()}
    assert all(retained[k] for k in ("selected_backend","model_load","jit_start","sigterm","native_failure","ninja"))
    configs=[read(p/"pre-model-config.json") for p in (q,n)]
    differences=diff(*configs)
    write(c/"resolved-development-startup-diff.json",{"boundary":"after worker assignments, before device/model initialization",
          "complete":differences,"later_N1_config":"unavailable before successful warmup/capture",
          "common_endpoints":[x["compilation_config"]["compile_ranges_endpoints"] for x in configs],
          "common_scheduler":[x["scheduler_config"]["max_num_batched_tokens"] for x in configs],
          "common_encoder_compilation":[x["compilation_config"]["compile_mm_encoder"] for x in configs],
          "resolution":"Checkpoint path, tokenizer path, model metadata, native quant objects and the FP8-specific custom-op/fusion defaults differ. Both launches inherited the historical compilation settings."})
    with (c/"startup-recovery/compiler-resumed-j1.csv").open() as f:
        monitor=list(csv.DictReader(f))
    write(c/"blocker.json",{"gate":"Native NVFP4 W4A4 execution on a real development request",
          "conclusion":"N1 could not complete startup with the automatically selected FlashInfer CUTLASS kernel. Native execution on a DocVQA request, N1 quality and a paired serving benefit remain unverified.",
          "first_control":q.name,"candidate_attempt":n.name,"automatic_backend":"FlashInferCutlassNvFp4LinearKernel",
          "real_n1_measured":0,"confirmation_runs":0,"confirmation_requests":0,"candidate_frozen":False,
          "initial_log":retained,"initial_log_sha256":file_hash(n/"server.log"),
          "cold_build":"Compiler started, engine received SIGTERM, native module load was interrupted. Sender of SIGTERM unknown.",
          "recovery":"The same installed recipe produced partial object files with two and then one Ninja job. The distribution stopped even with a dedicated launcher and one compiler job. No backend, checkpoint, system service, serving setting or dependency was changed.",
          "last_single_job_observation":monitor[-1],"local_artifacts":local,
          "evidence_limit":"The guest ring buffer contains an OOM kill of a CUDA compiler. Its relationship to the later distribution shutdowns is unresolved. A sampled free-memory value cannot identify the cause. Full steady-state GPU residency and a memory/quality/performance tradeoff were not measured for N1.",
          "override_disposition":"The plan permits a native CUTLASS override after observed fallback. The automatic path selected native W4A4 and failed during the build; no W4A16 or emulation fallback was observed.",
          "decision":"Retain official historical Q1. Preserve the interrupt instead of recording an N1 latency, an accuracy score or a zero throughput."})
    write(c/"development-gate.json",{"passed":False,"state":"blocked before N1 readiness","execution_gate":"unmet",
          "Q1_measured_requests":20,"N1_measured_requests":0,"paired_development_quality":"unmeasured",
          "matched_profiles":0,"confirmation_authorized":False,"detail":"blocker.json"})


if __name__=="__main__":
    close(Path(sys.argv[1]).resolve())
