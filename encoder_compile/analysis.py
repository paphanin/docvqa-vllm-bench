"""Reconstruct inputs, compilation evidence and the development gate offline."""
import csv
import gzip
import json
import re
from collections import Counter, defaultdict

from bench.analysis import observed_run
from bench.files import DATA, ROOT, digest, encode, file_hash, keyed, read, rel, rows, write
from bench.report_parts import metric_snapshot
from bench.study import gate
from matched_profile.analysis import concurrency, valid_request_clock, wire
from matched_profile.timeline import BATCH, ENCODER, analyze_trace, owner, save_csv, scope_index
from .plan import FLAG, diff

PREFIX="docvqa.vision_call/"
CLASSES={"Qwen3_VisionPatchEmbed","Qwen3_VisionBlock"}


def config_audit(campaign, plan, qjob, ejob):
    paths=[campaign/"runs"/j["id"] for j in (qjob,ejob)]
    qs,es=(read(p/"resolved-config.json") for p in paths)
    raw=diff(qs,es)
    explanations={
        "compilation_config."+FLAG:"Sole requested policy change.",
        "compilation_config.cache_dir":"Native compiler artifact directory derived from the configuration hash.",
        "compilation_config.local_cache_dir":"Native local compiled-artifact path.",
        "compilation_config.traced_files":"Compiler dependency inventory.",
        "compilation_config.compilation_time":"Runtime decoder compilation accounting.",
        "compilation_config.encoder_compilation_time":"Runtime encoder compilation accounting.",
        "compilation_config.enabled_custom_ops.quant_fp8":"CustomOp construction count. FP8 implementation and selection remain verified by the live worker.",
        "instance_id":"Fresh process identity.",
        "quant_config":"FP8 Python object address. Underlying class and actual worker kernels are checked.",
        "profiler_config.torch_profiler_dir":"Run-local diagnostic export path."}
    qv,ev=(read(p/"vision-identity.json") for p in paths)
    valid_quant=all(re.sub(r" at 0x[0-9a-fA-F]+","",c["quant_config"]) == "<vllm.model_executor.layers.quantization.fp8.Fp8Config object>" for c in (qs,es))
    checks={"requested":list(plan["requested_diff"])==["compile."+FLAG],
            "resolved_flag":raw.get("compilation_config."+FLAG)=={"Q1":False,"E1":True},
            "quantization":valid_quant,"common_worker":all(read(p/"controls.json")==plan["common_controls"] for p in paths),
            "vision_identity":all(qv[k]==ev[k] for k in qv if k!="supported_modules"),
            "same_modules":set(qv["supported_modules"])==set(ev["supported_modules"]),
            "known_differences":set(raw)<=set(explanations)}
    return {"Q1":paths[0].name,"E1":paths[1].name,"raw":raw,"explanations":{k:explanations.get(k) for k in raw},
            "checks":checks,"passed":all(checks.values()),"unexplained":sorted(set(raw)-set(explanations))}


def vision_trace(path,dest,after,arm):
    with gzip.open(next((path/"traces").glob("rank0.*.pt.trace.json.gz")),"rt") as f:
        events=[e for e in json.load(f)["traceEvents"] if e.get("ph")=="X"]
    marks=[e for e in events if e["name"].startswith(PREFIX) and e.get("cat")=="user_annotation"]
    calls=scope_index(marks)
    enc=scope_index([e for e in events if e["name"]==ENCODER])
    batches=sorted((e for e in events if BATCH.fullmatch(e["name"])),key=lambda e:e["ts"])
    for i,b in enumerate(batches,1):
        b["batch_id"]=i
    bs=scope_index(batches)
    launches=defaultdict(set)
    nested=Counter()
    for e in events:
        name=e["name"]
        if e.get("cat") in ("cuda_driver","cuda_runtime"):
            call=owner(calls,e)
            corr=e.get("args",{}).get("correlation")
            if corr is not None:
                launches[corr].add(id(call) if call else 0)
        elif "Torch-Compiled Region" in name:
            call=owner(calls,e)
            if call:
                nested[id(call)]+=1
    device=defaultdict(Counter)
    for e in events:
        if e.get("cat")!="kernel" or e.get("args",{}).get("device")!=0:
            continue
        owners=launches.get(e["args"].get("correlation"),set())
        if len(owners)==1:
            d=device[next(iter(owners))]
            d["kernels"]+=1
            d["duration_us"]+=e["dur"]
            d["graph_nodes"]+=int(bool(e["args"].get("graph id",0)))
    records=[]
    keys=Counter()
    for m in sorted(marks,key=lambda e:e["ts"]):
        key=m["name"][len(PREFIX):]
        cls,module,branch,line=key.split("/")
        b=owner(bs,m)
        d=device[id(m)]
        records.append({"class":cls,"module":module,"branch":branch,"source_line":line,"batch":b["batch_id"] if b else None,
                        "native_batch_scope":b["name"] if b else None,"inside_encoder":owner(enc,m) is not None,
                        "host_start_us":m["ts"],"host_duration_us":m["dur"],"kernels":d["kernels"],
                        "summed_kernel_ms":d["duration_us"]/1000,"graph_nodes":d["graph_nodes"],"compiled_regions_nested":nested[id(m)]})
        keys[key]+=1
    fields=["class","module","branch","source_line","batch","native_batch_scope","inside_encoder","host_start_us","host_duration_us","kernels","summed_kernel_ms","graph_nodes","compiled_regions_nested"]
    save_csv(dest/"vision-calls.csv",records,fields)
    supported={m["class"] for m in after["vision"].values()}
    def verified(row):
        m=after["vision"][row["module"]]
        if not row["kernels"] or not row["inside_encoder"] or not row["batch"]:
            return False
        if arm=="Q1":
            return row["branch"]=="eager-disabled" and m["do_not_compile"]
        return ((row["branch"] in ("aot-loaded","aot-fresh") and m["aot_callable_present"])
                or (row["branch"]=="native-compiled-wrapper" and row["compiled_regions_nested"]>0))
    actual=[r for r in records if verified(r)]
    totals={}
    for cls in sorted(supported):
        selected=[r for r in records if r["class"]==cls]
        checked=[r for r in actual if r["class"]==cls]
        totals[cls]={"calls":len(selected),"verified":len(checked),"modules":len({r["module"] for r in checked}),
                     "branches":dict(Counter(r["branch"] for r in selected)),"kernels":sum(r["kernels"] for r in checked),
                     "batches":sorted({r["batch"] for r in checked})}
    return {"classes":totals,"matches_completed_worker_counter":dict(keys)==after["calls"],
            "expected_execution_verified":{r["class"] for r in actual}==CLASSES and dict(keys)==after["calls"],
            "encoder_call_graph_nodes":sum(r["graph_nodes"] for r in records)}


def classify_activities(dest):
    exclusive=Counter()
    with (dest/"device-activities.csv").open() as f:
        for r in csv.DictReader(f):
            if r["activity"]!="kernel" or r["scope"]!="encoder":
                continue
            name=r["trace_name"].lower()
            if "triton" in name and "fused" in name:
                label="named fused Triton kernels"
            elif r["family"]=="FlashAttention" or "fmha" in name:
                label="attention"
            elif any(s in name for s in ("gemm","gemv","cutlass::kernel")):
                label="matrix"
            else:
                label="other"
            exclusive[label]+=float(r["sum_activity_ms"])
    return dict(exclusive)


def inspect(campaign,plan,job):
    path=campaign/"runs"/job["id"]
    dest=campaign/"analysis"/path.name
    dest.mkdir(parents=True,exist_ok=True)
    manifest=keyed(rows(DATA/("eval_manifest.jsonl" if job["pair"] else "dev_manifest.jsonl")))
    obs,_=observed_run(path,manifest)
    actual=rows(path/"measured/requests.jsonl")
    inputs=keyed(rows(campaign/"inputs.jsonl"))
    profile=job["profile"]
    order=plan["orders"][str(job["pair"])]
    launch=read(path/"launch.json")
    bounds=read(path/"boundaries.json")
    b,a=(read(path/f"counters-{t}.json") for t in ("before","after"))
    start,before,after=(read(path/f"compiler-{t}.json") for t in ("startup","before","after"))
    s=read(path/"summary.json")
    grids=a["observed_grids"][len(b["observed_grids"]):]
    spans=a["profile_encoder_including_transfers_ms"][len(b["profile_encoder_including_transfers_ms"]):]
    log=(path/"server.log").read_bytes()
    window=read(path/"measured-log-window.json")
    segment=log[window["start_byte"]:window["end_byte"]].decode(errors="replace")
    pattern=r"compilation took|compiling (?:a |the )?graph|loaded .*compiled|autotun|graph[ _-]?break|compil[eation]+ cache"
    notices=[l for l in segment.splitlines() if re.search(pattern,l,re.I)]
    native_log=[l for l in log.decode(errors="replace").splitlines() if re.search(r"\[Qwen3_Vision(PatchEmbed|Block)\]|AOT.*(load|compil)|loading.*(compil|artifact)|[Ee]ncoder compilation",l,re.I)]
    (dest/"compiler-log-excerpts.txt").write_text("\n".join(native_log)+"\n",encoding="utf-8")
    compiler_diff=diff(before["stats"],after["stats"])
    warm_state={label:dict(Counter((m["class"]+"/"+("eager" if m["do_not_compile"] else "AOT loaded" if m["aot_loaded_from_disk"] else "AOT fresh" if m["aot_callable_present"] else "compiled" if m["compiled_boolean"] else "pending")) for m in snap["vision"].values())) for label,snap in (("startup",start),("after_warmup",before))}
    warm_times=read(path/"warmup-boundaries.json")
    warm_ok=True
    for c in plan["warmup"]["concurrencies"]:
        warm=rows(path/"warmup"/f"c{c}"/"requests.jsonl")
        warm_ok &= [r["sample_id"] for r in warm]==plan["warmup"]["samples"] and concurrency(warm)==c and all(r["status"]=="completed" and r["request_sha256"]==inputs[r["sample_id"]]["request_sha256"] and r["t_ready"]<bounds["after_warmup"]["monotonic_ns"] for r in warm)
    checks={"order":order==obs["sample_order"]==[r["sample_id"] for r in actual] and digest(encode(order))==job["order_sha256"],
            "inputs":all(all(r[k]==inputs[r["sample_id"]][k] for k in ("request_sha256","request_path","image_sha256","question_sha256"))
                         and r["offline_grid_thw"]==inputs[r["sample_id"]]["processor"]["grid_thw"]
                         and (r["prompt_tokens"] is None or r["prompt_tokens"]==inputs[r["sample_id"]]["processor"]["prompt_tokens"]) for r in actual),
            "wire":all(wire(r)[0] for r in actual if r["status"]=="completed"),"clock":all(valid_request_clock(r) for r in actual),
            "concurrency":concurrency(actual)==4,"warmups":bool(warm_ok),"worker_controls":read(path/"controls.json")==plan["common_controls"],
            "encoder_graphs_off":not after["encoder_graph_manager_present"],"fresh_owned_cleanup":read(path/"startup.json")["process_group"]==read(path/"cleanup.json")["owned_process_group"],
            "profiler_policy":(("--profiler-config" in launch["argv"])==profile==(path/"traces").exists()==("start_profile_sent" in bounds)==(after["diagnostic_tool"] is not None))}
    t=v=None
    categories={}
    if profile:
        t=analyze_trace(path,bounds,actual,dest)
        v=vision_trace(path,dest,after,job["arm"])
        categories=classify_activities(dest)
        checks.update(vision_path=v["expected_execution_verified"],observed_grids=Counter(tuple(g["grid_thw"]) for g in grids)==Counter(tuple(inputs[k]["processor"]["grid_thw"]) for k in order),
                      traces_enclose=all(rec["encloses_all_client_lifetimes"] for rec in t["clocks"].values()),
                      scope_totals=abs(sum(categories.values())-t["worker_summed_ms"]["encoder kernels"])<1e-5,
                      encoder_has_no_graph_nodes=v["encoder_call_graph_nodes"]==0 and not any(r["graph_node"]=="True" and r["scope"]=="encoder" for r in csv.DictReader((dest/"device-activities.csv").read_text().splitlines())))
    else:
        checks["unprofiled"]=not after["calls"] and not spans and not grids
    steady=not (notices or compiler_diff or diff(before["vision"],after["vision"]) or
                before["encoder_compile_seconds"]!=after["encoder_compile_seconds"] or before["decoder_compile_seconds"]!=after["decoder_compile_seconds"]
                or (t and t["compile_or_capture_trace_events"]))
    server_means={}
    old,new=(metric_snapshot(path/f"metrics-{side}.txt") for side in ("before","after"))
    for field in ("request_render_duration","request_queue_time","request_prefill_time","request_decode_time","time_to_first_token"):
        key="vllm:"+field+"_seconds_"
        n=new.get(key+"count",0)-old.get(key+"count",0)
        if n:
            server_means[field]={"count":n,"mean_ms":1000*(new[key+"sum"]-old.get(key+"sum",0))/n}
    w=read(path/"worker.json")
    capture=read(path/"capture.json")
    resource={"startup_s":read(path/"startup.json")["duration_ns"]/1e9,"capture_s":capture["duration_ns"]/1e9,
              "capture_delta_mib":capture["native_device_delta_bytes"]/2**20,
              "encoder_compile_s_at_start":start["encoder_compile_seconds"],"encoder_compile_s_after_warm":before["encoder_compile_seconds"],
              "decoder_compile_s_at_start":start["decoder_compile_seconds"],"warmup_s":sum(x["end"]["monotonic_ns"]-x["start"]["monotonic_ns"] for x in warm_times)/1e9,
              "worker_allocated_after_capture_mib":w["cuda_allocated_bytes_after_capture"]/2**20,"worker_reserved_after_capture_mib":w["cuda_reserved_bytes_after_capture"]/2**20,
              "worker_startup_peak_mib":w["cuda_peak_allocated_bytes_startup"]/2**20,"worker_peak_mib":a["peak_allocated_bytes"]/2**20,
              "worker_allocated_end_mib":a["allocated_bytes"]/2**20,"worker_reserved_end_mib":a["reserved_bytes"]/2**20,"device_sample_peak_mib":obs["peak_device_mib"]}
    result={"job":job,"checks":checks,"summary":s,"resources":resource,"steady":bool(steady),"cache_state":warm_state,"compiler_counter_diff":compiler_diff,
            "timed_log_notices":notices,"server_request_means":server_means,"trace":t,"vision":v,"encoder_kernel_ms":categories,
            "encoder_stream_event_ms":spans,"observed_grids":grids,"profiler_export_s":(bounds["stop_profile_ack"]["monotonic_ns"]-bounds["stop_profile_sent"]["monotonic_ns"])/1e9 if profile else None}
    write(dest/"inspection.json",result)
    return result


def development_gate(campaign,plan):
    jobs=plan["jobs"][:4]
    results=[inspect(campaign,plan,j) for j in jobs]
    controls={}
    for mode,q,e in (("off",0,1),("on",3,2)):
        audit=config_audit(campaign,plan,jobs[q],jobs[e])
        write(campaign/f"resolved-dev-{mode}-diff.json",audit)
        controls[mode]={"resolved_controls":audit["passed"],"quality":gate(results[q]["summary"],results[e]["summary"],plan["guardrail"])}
    checks={"comparisons":all(all(c.values()) for c in controls.values()),"all_run_checks":all(all(r["checks"].values()) for r in results),
            "warmed_serving":all(r["steady"] for r in results)}
    g={"passed":all(checks.values()),"checks":checks,"paired":controls,"per_job":{r["job"]["id"]:{"checks":r["checks"],"steady":r["steady"],"quality":{k:r["summary"][k] for k in ("outcome_anls","outcome_em","failures","truncations")}} for r in results}}
    write(campaign/"development-gate.json",g)
    return g
