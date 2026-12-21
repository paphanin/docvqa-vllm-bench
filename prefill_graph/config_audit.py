"""Explain every live Q1/P1 config difference while retaining the full raw values."""
import re

from bench.files import file_hash, read, write
from .campaign import FIELD, SIZES, differences


def audit_config_pair(campaign,plan,pair):
    jobs={j["arm"]:j for j in plan["jobs"] if j["pair"]==pair}
    dirs=[campaign/"runs"/jobs[arm]["id"] for arm in ("Q1","P1")]
    configs=[read(d/"resolved-config.json") for d in dirs]
    raw=differences(*configs)
    policy={"compilation_config."+s for s in (FIELD,"cudagraph_capture_sizes",
                                               "max_prefill_cudagraph_capture_tokens","max_cudagraph_capture_size")}
    runtime={
        "compilation_config.cache_dir":"Compiler-resolved artifact directory. Original launch supplies no cache path.",
        "compilation_config.local_cache_dir":"Generated local compilation-cache path.",
        "compilation_config.compilation_time":"Measured compilation wall time retained in vLLM runtime bookkeeping.",
        "compilation_config.traced_files":"Compiler bookkeeping for source dependencies after cache load or tracing.",
        "compilation_config.enabled_custom_ops.quant_fp8":"Occurrence counter updated by CustomOp construction. The custom_ops selection and worker FP8 methods are identical.",
        "instance_id":"Automatically generated engine instance ID.",
        "quant_config":"Python object identity. The FP8 class, checkpoint quantization config, live linear methods and kernels agree.",
        "profiler_config.torch_profiler_dir":"Run-specific output directory for the development traces."}
    explanation={k:("Requested prefill token list." if k.endswith("."+FIELD) else
                    "Derived by vLLM from the split capture lists.") if k in policy else runtime.get(k)
                 for k in raw}
    issues=[k for k,why in explanation.items() if why is None]
    live=[cfg["compilation_config"] for cfg in configs]
    for opts, sizes in zip(live,([1,2,4,8],SIZES)):
        assert opts[FIELD]==sizes and opts["cudagraph_capture_sizes"]==sorted(set(sizes)|{3})
        assert opts["max_cudagraph_capture_size"]==opts["max_prefill_cudagraph_capture_tokens"]==max(sizes)
        assert opts["compile_ranges_endpoints"]==[8192] and opts["decode_cudagraph_capture_request_sizes"]==[1,2,3,4]
    assert {re.sub(" at 0x[0-9a-fA-F]+","",x["quant_config"]) for x in configs}=={
               "<vllm.model_executor.layers.quantization.fp8.Fp8Config object>"}
    assert all(read(d/"worker.json")["linear_kernels"]==plan["identity"]["worker_identity"]["linear_kernels"] for d in dirs)
    assert set(raw)>=policy
    result={"pair":pair,"runs":[d.name for d in dirs], "original_launch_input_diff":plan["launch_config_diff"],
            "explicit_maximum_or_legacy_values_in_original_launch":plan["explicit_legacy_or_caps"],
            "profile":pair==0,"complete_resolved_differences":raw,"explanations":explanation,
            "unexplained_fields":issues,"passed":not issues,"resolved_config_sha256":[file_hash(d/"resolved-config.json") for d in dirs]}
    write(campaign/("config-diff.json" if not pair else f"pair-{pair}-config-audit.json"),result)
    if issues:
        raise ValueError(f"Unexpected resolved config differences: {issues}")
    return result


if __name__=="__main__":
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument("campaign",type=Path)
    parser.add_argument("pair",type=int,choices=(0,1,2,3))
    args=parser.parse_args()
    audit_config_pair(args.campaign,read(args.campaign/"plan.json"),args.pair)
