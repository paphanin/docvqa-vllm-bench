"""Bind the frozen streaming collector to the corrected worker and policy check."""
from unittest.mock import patch

from bench.files import encode, file_hash, read, write
from bench.study import check_worker
from encoder_compile import collect as existing
from encoder_compile.plan import NATIVE_ARGS
from matched_profile.plan import normalized_argv
from .plan import collection_sources
from .policy import ENDPOINT, E, FLAG, Q, WORKER, validate_boundary


def launch_args(*args, **kwargs):
    cmd=NATIVE_ARGS(*args, **kwargs)
    i=cmd.index("--worker-cls")+1
    assert cmd[i]=="bench.worker.EvidenceWorker"
    cmd[i]=WORKER
    return cmd


def check_run(path, cfg, plan, job):
    launch=read(path/"launch.json")
    worker=read(path/"worker.json")
    controls=check_worker(cfg,worker)
    write(path/"controls.json",controls)
    pre=read(path/"pre-model-policy.json")
    validate_boundary(pre)
    assert pre["campaign"]==plan["campaign"] and pre["arm"]==job["arm"] and pre["plan_sha256"]==file_hash(path.parents[1]/"plan.json")
    assert file_hash(path/"pre-model-config.json")==pre["config_sha256"]
    identity=plan["identity"]
    expected=list(identity["profile_argv" if job["profile"] else "base_argv"])
    expected[expected.index("--worker-cls")+1]=WORKER
    expected[expected.index("--compilation-config")+1]=encode(cfg["compile"]).decode()
    assert normalized_argv(launch["argv"])==expected and launch["revision"]==identity["revision"]
    assert controls==plan["common_controls"] and file_hash(path/"packages.txt")==plan["packages_sha256"]
    for name, required in identity["worker_identity"].items():
        if worker[name]!=required:
            raise ValueError(f"Worker identity mismatch for {name}: {worker[name]} vs {required}")
    for name in ("pre-model-config.json","resolved-config.json","final-worker-config.json"):
        resolved=read(path/name)
        comp=resolved["compilation_config"]
        assert comp[FLAG]==(job["arm"]==E) and not comp["cudagraph_mm_encoder"]
        assert comp["compile_ranges_endpoints"]==[ENDPOINT] and resolved["scheduler_config"]["max_num_batched_tokens"]==ENDPOINT
        assert comp["prefill_cudagraph_capture_token_sizes"]==[1,2,4,8] and comp["decode_cudagraph_capture_request_sizes"]==[1,2,3,4]
    v=read(path/"vision-identity.json")
    assert not v["encoder_graph_manager_present"] and len(v["supported_modules"])==1+v["vision_depth"]
    assert all(m["do_not_compile"]==(job["arm"]==Q) for m in v["supported_modules"].values())
    write(path/"compatible-worker-check.json",{"passed":True,"pre_model":pre,
          "final_sha256":file_hash(path/"final-worker-config.json"),"frozen_collection_sources":plan["source"]})


def collect(campaign,plan,confirmation):
    if collection_sources()!=plan["source"]:
        raise ValueError("Collection sources differ from the frozen plan")
    # Substitute only the original collector's launch builder and worker audit.
    # Warmups, client, timers, boundary observers, scorer and process cleanup
    # all execute the same functions as in the archived encoder comparison.
    with patch.object(existing,"observer_args",launch_args), patch.object(existing,"worker_checks",check_run):
        existing.collect(campaign,plan,confirmation)
