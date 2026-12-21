"""Audit a stopped worker using its own engine log and the pinned call path."""
import ast
import json
import re
from pathlib import Path

from bench.files import ROOT, file_hash, read, rel, write
from matched_profile.plan import normalized_argv
from .plan import FLAG, diff


def logged_config(line):
    """Split the engine's repr at its named fields; accept only literal data."""
    head,comp=line.split(" with config: ",1)[1].split("compilation_config=",1)
    comp,kernel=comp.rsplit(", kernel_config=",1)
    comp=re.sub(r"<([A-Za-z_][A-Za-z_0-9]*\.[A-Za-z_0-9]+): [^>]+>",r"'\1'",comp)
    return {"engine_fields_before_compilation":head,"compilation_config":ast.literal_eval(comp),"kernel_config":kernel}


def retain_sources(campaign,plan):
    result=campaign/"source/failure-path.json"
    env=read(campaign/"environment.json")
    installed=Path(env["installed_vllm_root"])
    sections={
        "vllm/config/compilation.py":[(1686,1691)],
        "vllm/compilation/piecewise_backend.py":[(132,149)],
        "vllm/compilation/backends.py":[(766,796)],
        "vllm/compilation/decorators.py":[(57,61),(533,552)],
        "vllm/model_executor/models/qwen3_vl.py":[(374,381),(447,458),(870,881),(898,911)],
        "vllm/v1/worker/gpu_worker.py":[(685,695)],
        "vllm/v1/worker/gpu/mm/encoder_runner.py":[(126,139),(160,172)],
        "bench/worker.py":[(25,36)],"bench/server.py":[(149,154)],
        "encoder_compile/worker.py":[(89,103)]}
    info={}
    for n,ranges in sections.items():
        path=installed/n[5:] if n.startswith("vllm/") else ROOT/n
        sha=file_hash(path)
        if n.startswith("vllm/") and n[5:] in env["installed_sha256"]:
            assert sha==env["installed_sha256"][n[5:]]
        if n.startswith("bench/"):
            files=read(campaign/"runs"/plan["jobs"][0]["id"]/"environment.json")["code"]["files"]
            assert sha==files[n]
        if n=="encoder_compile/worker.py":
            assert sha==plan["collector_sha256"]["worker.py"]
        lines=path.read_text().splitlines()
        info[n]={"sha256":sha,"source":str(path),"excerpts":[{"first_line":lo,"last_line":hi,"text":"\n".join(lines[lo-1:hi])} for lo,hi in ranges]}
    write(result,info)
    return info


def stopped_startup(campaign,plan,qjob,ejob):
    paths=[campaign/"runs"/j["id"] for j in (qjob,ejob)]
    q,e=paths
    logs=[(p/"server.log").read_bytes().decode(errors="replace").split("\n") for p in paths]
    def hits(log,needle):
        return [{"line":i,"text":l.rstrip("\r")} for i,l in enumerate(log,1) if needle in l]
    if not hits(logs[1],"piecewise_backend.py\", line 143") or not hits(logs[1],"AssertionError"):
        return None
    configs=[]
    for p,lines in zip(paths,logs):
        entries=hits(lines,"Initializing a V1 LLM engine")
        assert len(entries)==1
        conf=logged_config(entries[0]["text"])
        configs.append(conf)
        write(campaign/"analysis"/(p.name+"-engine-init.json"),{"source":rel(p/"server.log"),"line":entries[0]["line"],**conf})
    engine_diff=diff(*configs)
    launches=[read(p/"launch.json") for p in paths]
    actual_args=[normalized_argv(k["argv"]) for k in launches]
    compilation=[]
    for args in actual_args:
        pos=args.index("--compilation-config")+1
        compilation.append(json.loads(args[pos]))
        args[pos]="<compilation-config>"
    native=read(q/"worker.json")
    archived=read(ROOT/plan["archived_resolved"])
    source=retain_sources(campaign,plan)
    endpoint=launches[1]["config"]["runtime"]["decoder_compile_range_endpoints"]
    budget=launches[1]["config"]["budget"]
    levels={"engine_logged_endpoints":{a:c["compilation_config"]["compile_ranges_endpoints"] for a,c in zip(("Q1","E1"),configs)},
            "native_q1_before_worker_override":native["native_compile_ranges_before_common_policy"],
            "worker_policy_supplied_both":{a:l["config"]["runtime"]["decoder_compile_range_endpoints"] for a,l in zip(("Q1","E1"),launches)},
            "observed_Q1_worker":native["compile"]["compile_ranges_endpoints"],"archived_Q1_worker":archived["compilation_config"]["compile_ranges_endpoints"],
            "E1_worker_final_snapshot":(e/"resolved-config.json").exists(),
            "E1_effective_last_endpoint_from_shared_worker_and_launch":max(endpoint),"scheduler_budget":budget,
            "derived_encoder_upper_bound_if_assertion_succeeds":2**31-1}
    events={k:hits(logs[1],pattern) for k,pattern in {
            "weights":"Model loading took","vision_attention":"for vit attention","language_linear":"Selected DeepGemmFp8BlockScaledMMKernel",
            "kv_layout":"KV cache layout","dummy_input":"Encoder cache will be initialized","patch_start":"[Qwen3_VisionPatchEmbed] Starting torch.compile",
            "patch_transform":"[Qwen3_VisionPatchEmbed] Dynamo bytecode transform time","block_compile":"[Qwen3_VisionBlock] Starting torch.compile",
            "patch_forward":"hidden_states = self.patch_embed(hidden_states)","assertion_site":'piecewise_backend.py", line 143',
            "assertion":"AssertionError","engine_exit":"Engine core initialization failed."}.items()}
    checks={"same_normalized_launch_except_compiler_flag":actual_args[0]==actual_args[1] and list(diff(*compilation))==[FLAG],
            "same_checkpoint_revision":all(l["revision"]==plan["identity"]["revision"] for l in launches),
            "same_environment":all(file_hash(p/"packages.txt")==plan["packages_sha256"] for p in paths),
            "single_logged_engine_difference":engine_diff=={"compilation_config."+FLAG:{"Q1":False,"E1":True}},
            "endpoint_override_common":levels["worker_policy_supplied_both"]["Q1"]==levels["worker_policy_supplied_both"]["E1"]==levels["observed_Q1_worker"]==levels["archived_Q1_worker"]==[8192],
            "logged_native_range":all(x==[2048] for x in levels["engine_logged_endpoints"].values()),
            "native_assertion_in_source":"last_compile_range.end\n                == vllm_config.scheduler_config.max_num_batched_tokens" in source["vllm/compilation/piecewise_backend.py"]["excerpts"][0]["text"],
            "actual_range_conflict":max(endpoint)!=budget==2048,
            "no_E1_client_or_profiler":not any((e/n).exists() for n in ("warmup","measured","traces","startup.json")),
            "traceback_in_native_encoder":all(events[k] for k in ("dummy_input","patch_start","patch_forward","assertion_site","assertion")),
            "cleanup":read(e/"cleanup.json")["exit_code"]==1}
    audit={"stage":"Engine initialization log precedes shared worker endpoint assignment. Complete post-initialization worker config is available only for Q1.",
           "requested_compile_diff":diff(*compilation),"complete_engine_logged_diff":engine_diff,"ranges":levels,"checks":checks,"passed":all(checks.values()),
           "original_logs":{a:rel(p/"server.log") for a,p in zip(("Q1","E1"),paths)}}
    write(campaign/"resolved-startup-diff.json",audit)
    refusal={"state":"blocked before readiness","native_error":"AssertionError at vllm/compilation/piecewise_backend.py:143",
             "reason":"Encoder startup requires the final compile range endpoint to equal the scheduler token budget before substituting its encoder-only int32 bound. The shared frozen worker sets 8192 while the scheduler supplies 2048.",
             "Q1":q.name,"E1":e.name,"E1_planned_development_requests":20,"E1_client_requests_attempted":0,
             "attempted_processes":sum((campaign/"runs"/j["id"]/"launch.json").is_file() for j in plan["jobs"]),
             "E1_startup_state":{"startup_completed":False,"full_worker_config_observed":False,"warmup_completed":False,"measured_window_entered":False,
                 "decoder_capture_completed":False,"real_request_vision_execution_verified":False},
             "evidence":events,"config_audit_passed":audit["passed"],"source_excerpts":"source/failure-path.json",
             "absent_comparisons":["paired timings","E1 answer quality","matched CUDA profiles","E1 first healthy startup, completed compiler cost and resident working set"],
             "earlier_optional_plugin_messages_in_both_logs":all(hits(log,"No module named 'b12x.integration'") for log in logs)}
    write(campaign/"analysis/startup-blocker.json",refusal)
    gate={"passed":False,"stage":"development","stop_reason":refusal["native_error"],
          "checks":{"native_E1_startup":False},"native_real_request_execution":"unavailable","development_quality":"unassessable",
          "configuration_diff":"resolved-startup-diff.json","evidence":"analysis/startup-blocker.json",
          "unstarted_jobs":[j["id"] for j in plan["jobs"] if not (campaign/"runs"/j["id"]).exists()]}
    write(campaign/"development-gate.json",gate)
    return refusal
