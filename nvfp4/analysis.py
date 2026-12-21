"""Reconcile frozen request instances, worker snapshots, trace correlations and monotonic samples."""
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from statistics import median

from bench.analysis import summarize
from bench.files import DATA, ROOT, file_hash, jsonl, keyed, read, rel, rows, write
from bench.report_parts import metric_snapshot
from bench.score import score
from encoder_compile.analysis import classify_activities
from matched_profile.analysis import concurrency, valid_request_clock, wire
from matched_profile.timeline import BATCH, ENCODER, analyze_trace, owner, save_csv, scope_index
from prefill_graph.results import coverage

NS=1_000_000_000
MIB=1<<20


def deployment(path):
    result=read(path/"module-identity.json")
    return result["nvfp4_language_kernels"] or read(path/"worker.json")["linear_kernels"]


def classify_kernel(name):
    n=name.lower()
    if "deep_gemm::sm120_fp8_fp4_gemm" in n:
        return "FP8 GEMM"
    fp4=any(s in n for s in ("nvfp4","e2m1","nv_float4","fp4"))
    if fp4 and (any(s in n for s in ("quantiz","quant_","_quant","fp4quant","quantnv","fp4_quant")) and "gemm" not in n):
        return "FP4 activation quantization or fusion"
    if fp4 and any(s in n for s in ("gemm","gemv","cutlass::kernel","blockscaledmma")):
        return "native FP4 GEMM"
    if "split_k_reduce" in n or "splitk_reduce" in n:
        return "split-K reduction"
    if "flash_fwd" in n or "flash_attn" in n or "fmha" in n:
        return "attention"
    if "quant" in n:
        return "other named quantization or fusion"
    if "gemm" in n or "gemv" in n:
        return "other named matrix"
    return "other or unidentified"


def trace(path, dest, records, arm):
    overview=analyze_trace(path,read(path/"boundaries.json"),records,dest)
    rank,=list((path/"traces").glob("rank0.*.pt.trace.json.gz"))
    with gzip.open(rank,"rt") as stream:
        data=json.load(stream)
    events=[e for e in data["traceEvents"] if e.get("ph")=="X"]
    batches=sorted([e for e in events if e.get("cat")=="user_annotation" and BATCH.fullmatch(e["name"])],key=lambda e:e["ts"])
    for i,b in enumerate(batches,1):
        b["step"]=i
    batch_idx=scope_index(batches)
    enc_idx=scope_index([e for e in events if e["name"]==ENCODER])
    api={}
    for e in events:
        if e.get("cat") in ("cuda_runtime","cuda_driver") and "launch" in e["name"].lower():
            b=owner(batch_idx,e)
            if b and not owner(enc_idx,e):
                api[e["args"].get("correlation")]=(b,e)
    kernels=[]
    for e in events:
        if e.get("cat")!="kernel" or e.get("args",{}).get("device")!=0:
            continue
        corr=e["args"].get("correlation")
        if corr not in api:
            continue
        b,launch=api[corr]
        kind=classify_kernel(e["name"])
        if kind in ("FP4 activation quantization or fusion","native FP4 GEMM","FP8 GEMM"):
            kernels.append({"batch":b["step"],"scope":b["name"],"kind":kind,"correlation":corr,"api":launch["name"],
                            "kernel":e["name"],"graph_id":e["args"].get("graph id"),"device_start_us":e["ts"],"device_duration_us":e["dur"]})
    save_csv(dest/"language-execution.csv",kernels,["batch","scope","kind","correlation","api","kernel","graph_id","device_start_us","device_duration_us"])
    sets=defaultdict(set)
    for k in kernels:
        sets[k["kind"]].add(k["batch"])
    sums=Counter()
    with (dest/"device-activities.csv").open() as f:
        for r in csv.DictReader(f):
            if r["scope"]=="encoder" and r["activity"]=="kernel":
                continue
            kind=r["activity"] if r["activity"]!="kernel" else classify_kernel(r["trace_name"]) if r["scope"]=="nonencoder forward" else "outside or unattributed kernels"
            sums[kind]+=float(r["sum_activity_ms"])
    native=sorted(sets["FP4 activation quantization or fusion"] & sets["native FP4 GEMM"])
    proof={"rank_trace":rel(rank),"observed_worker_kernels":deployment(path),"language_device_counts":dict(Counter(r["kind"] for r in kernels)),
           "native_fp4_quantization_and_gemm_same_real_batches":native,"fp8_gemm_batches":sorted(sets["FP8 GEMM"]),
           "verified":bool(native) if arm=="N1" else bool(sets["FP8 GEMM"]),
           "encoder_summed_ms":classify_activities(dest),"other_activity_summed_ms":dict(sums),"trace":overview}
    write(dest/"trace-evidence.json",proof)
    return proof


def timeline(records,samples):
    terminal=lambda r:r["t_ready"] or r["t_failure"]
    points=sorted([(r["t_submit"],1,i) for i,r in enumerate(records)]+[(terminal(r),-1,i) for i,r in enumerate(records)])
    live=set()
    entered=None
    spans=[]
    for stamp,delta,i in points:
        if delta==-1:
            if len(live)==4:
                spans.append((stamp-entered,entered,stamp,tuple(sorted(live))))
            live.remove(i)
        else:
            live.add(i)
            if len(live)==4:
                entered=stamp
    pauses=[]
    for duration,lo,hi,indices in spans:
        if duration<2.5*NS:
            continue
        nearby=[s for s in samples if int(s["query_before_perf_counter_ns"])<=hi and int(s["query_after_perf_counter_ns"])>=lo]
        pauses.append({"start_ns":lo,"end_ns":hi,"seconds":duration/NS,"requests":[{k:r[k] for k in
            ("sample_id","page_id","t_submit","t_first_content","t_ready","t_failure","prompt_tokens","output_tokens","finish_reason")}
            for r in (records[i] for i in indices)],"bracket_overlapping_gpu_samples":nearby})
    return {"longest_four_busy_no_terminal_s":max(v[0] for v in spans)/NS,"pauses":pauses}


def inspect(c, plan, job, path):
    dest=c/"analysis"/path.name
    dest.mkdir(parents=True,exist_ok=True)
    record=rows(path/"measured/requests.jsonl")
    spec=plan["instances"][str(job["pair"])]
    items=rows(ROOT/spec["file"])
    pages=keyed(rows(DATA/("eval_manifest.jsonl" if job["pair"] else "dev_manifest.jsonl")))
    expected=[{**pages[i["page_id"]],"sample_id":i["instance_id"]} for i in items]
    scores=score(expected,record)
    stored=rows(path/"scores.jsonl")
    assert [{k:v for k,v in s.items() if k not in ("page_id","pass_index")} for s in stored]==scores
    s=summarize(record,scores)
    assert s==read(path/"summary.json") and s["expected"]==len(items)
    assert [r["sample_id"] for r in record]==[i["instance_id"] for i in items]
    wires=[wire(r) for r in record]
    assert all(w[0] for w in wires) and all(valid_request_clock(r) for r in record) and concurrency(record)==4
    assert all((r["page_id"],r["request_sha256"],r["offline_prompt_tokens"])==(i["page_id"],i["request_sha256"],i["expected_prompt_tokens"])
               for r,i in zip(record,items,strict=True))
    before,after=(read(path/f"compiler-{k}.json") for k in ("before","after"))
    images={k:v-before["images"].get(k,0) for k,v in after["images"].items()}
    steps=rows(path/"dispatch.jsonl")
    graph=coverage(steps)
    assert json.loads(json.dumps(graph))==read(path/"graph-coverage.json")
    worker=read(path/"worker.json")
    counters=read(path/"counters-after.json")
    capture=read(path/"capture.json")
    warm=read(path/"warmup-boundaries.json")
    startup=read(path/"startup.json")
    with (path/"gpu.csv").open() as f:
        samples=list(csv.DictReader(f))
    assert samples and [int(r["sequence"]) for r in samples]==list(range(len(samples)))
    spans=[(int(r["query_before_perf_counter_ns"]),int(r["query_after_perf_counter_ns"])) for r in samples]
    assert all(lo<=hi for lo,hi in spans) and all(a[1]<b[0] for a,b in zip(spans,spans[1:]))
    lo=min(r["t_submit"] for r in record)
    hi=max(r["t_ready"] or r["t_failure"] for r in record)
    serving=[r for (a,b),r in zip(spans,samples) if a<=hi and b>=lo and r["query_status"]=="ok"]
    pauses=timeline(record,samples)
    write(dest/"pause-audit.json",pauses)
    m0,m1=(metric_snapshot(path/f"metrics-{k}.txt") for k in ("before","after"))
    hist={}
    for stage in ("request_queue_time","request_render_duration","request_prefill_time","request_decode_time"):
        prefix=f"vllm:{stage}_seconds_"
        n=m1[prefix+"count"]-m0[prefix+"count"]
        hist[stage]={"n":n,"mean_ms":(m1[prefix+"sum"]-m0[prefix+"sum"])*1000/n if n else None}
    window=read(path/"measured-log-window.json")
    text=(path/"server.log").read_bytes()
    notices=[line for line in text[window["start_byte"]:window["end_byte"]].decode(errors="replace").splitlines()
             if re.search(r"compil(?:e|ing|ation)|autotun|recompil|graph capture",line,re.I)]
    warnings=[line for line in text.decode(errors="replace").splitlines() if "global scale is different" in line.lower()]
    prof=job["profile"]
    assert prof==(path/"traces").exists()==("--profiler-config" in read(path/"launch.json")["argv"])
    proof=trace(path,dest,record,job["arm"]) if prof else None
    if prof:
        observed=counters["observed_grids"][len(read(path/"counters-before.json")["observed_grids"]):]
        assert Counter(tuple(g["grid_thw"]) for g in observed)==Counter(tuple(r["offline_grid_thw"]) for r in record)
    steady=(before["compiler"]==after["compiler"] and before["decoder_compile_seconds"]==after["decoder_compile_seconds"] and
            before["encoder_compile_seconds"]==after["encoder_compile_seconds"]==0 and not notices and
            (not proof or not proof["trace"]["compile_or_capture_trace_events"]))
    resource={"startup_s":startup["duration_ns"]/NS,"warmup_s":sum((p["end"]["monotonic_ns"]-p["start"]["monotonic_ns"])/NS for p in warm),
              "compile_at_start_s":read(path/"compiler-startup.json")["decoder_compile_seconds"],"compile_after_warm_s":before["decoder_compile_seconds"],
              "capture_s":capture["duration_ns"]/NS,"capture_device_delta_MiB":capture["native_device_memory_change_bytes"]/MIB,
              "model_load_MiB":worker["model_memory_usage_bytes"]/MIB,"parameter_MiB":sum(worker["parameter_bytes_by_device"].values())/MIB,
              "unique_storage_MiB":read(path/"module-identity.json")["unique_model_parameter_and_buffer_storage_bytes"]/MIB,
              "allocated_end_MiB":counters["allocated_bytes"]/MIB,"reserved_end_MiB":counters["reserved_bytes"]/MIB,
              "peak_worker_MiB":counters["peak_allocated_bytes"]/MIB,"peak_startup_worker_MiB":worker["cuda_peak_allocated_bytes_startup"]/MIB,
              "peak_device_serving_MiB":max((float(r["memory.used [MiB]"]) for r in serving if r["memory.used [MiB]"]!="unknown"),default=None),
              "KV_MiB":worker["cache"]["kv_cache_memory_bytes"]/MIB,"KV_blocks":worker["cache"]["num_gpu_blocks"]}
    checks={"body_and_ordinal_order":True,"wire_and_clocks":True,"scores_regenerated":True,
            "actual_scheduled_and_executed_images":all(images.get(k)==len(items) for k in ("executed_image_items","returned_items","scheduled_encoder_items")),
            "scheduled_prompt_tokens":graph["all"]["prefill_tokens"]==spec["scheduled_prompt_tokens"],
            "prompt_usage":all(r["prompt_tokens"]==i["expected_prompt_tokens"] for r,i in zip(record,items) if r["status"]=="completed"),
            "no_graph_selection_without_replay_witness":graph["all"]["graph_selected_without_marker"]==0,
            "sampling":bool(serving),"process_cleanup":startup["process_group"]==read(path/"cleanup.json")["owned_process_group"],
            "trace":proof is None or proof["verified"] and all(v["encloses_all_client_lifetimes"] for v in proof["trace"]["clocks"].values())}
    passes=[]
    for p in sorted(set(r["pass"] for r in record)):
        rr=[r for r in record if r["pass"]==p]
        a=min(r["t_submit"] for r in rr)
        b=max(r["t_ready"] or r["t_failure"] for r in rr)
        passes.append({"pass":p,"first_submit_relative_s":(a-lo)/NS,"last_terminal_relative_s":(b-lo)/NS,
                       "completed":sum(r["status"]=="completed" for r in rr),"completed_per_s_within_overlapping_pass":
                       sum(r["status"]=="completed" for r in rr)*NS/(b-a)})
    save_csv(dest/"passes.csv",passes)
    out={"job":job,"directory":path.name,"summary":s,"resources":resource,"checks":checks,"images":images,"graph":graph,
         "steady":steady,"sample_count":len(samples),"serving_samples":len(serving),"query_errors":sum(r["query_status"]!="ok" for r in samples),
         "median_query_interval_ms":median((b[0]-a[0])/1e6 for a,b in zip(spans,spans[1:])) if len(spans)>1 else None,
         "compiler_before":before["compiler"],"compiler_after":after["compiler"],"measured_notices":notices,
         "scale_warnings":warnings,"stage_means":hist,"native_trace":proof["verified"] if proof else None,
         "pause_count":len(pauses["pauses"]),"longest_full_gap_s":pauses["longest_four_busy_no_terminal_s"],
         "instance_id":read(path/"pre-model-config.json")["instance_id"],"kernels":deployment(path)}
    write(dest/"inspection.json",out)
    return out
