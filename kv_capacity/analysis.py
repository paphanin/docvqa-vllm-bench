"""Offline scoring and capacity accounting for the frozen C=8 comparison."""
import csv
import json
import re
import sys
from collections import Counter, deque
from pathlib import Path
from statistics import geometric_mean, mean

from bench.analysis import paired_scores, summarize
from bench.files import DATA, ROOT, file_hash, jsonl, keyed, read, rel, rows, write
from bench.report_parts import metric_snapshot
from bench.score import score
from bench.study import gate
from matched_profile.analysis import concurrency, valid_request_clock, wire
from matched_profile.plan import normalized_argv
from nvfp4_followup.analysis import csv_file
from prefill_graph.campaign import differences

ARMS = ("K0", "K1")
BUDGET = {"K0": 768 << 20, "K1": 1536 << 20}
METRICS = ("outcome_anls", "outcome_em", "text_anls", "text_em")
NS = 1_000_000_000
MIB = 1 << 20


def terminal(r):
    return r["t_ready"] or r["t_failure"]


def overlaps(sample, start, end):
    return int(sample["query_before_perf_counter_ns"]) <= end and int(sample["query_after_perf_counter_ns"]) >= start


def timeline(records, gpu):
    """Replay the actual slot lifecycle, including failures and the final drain."""
    events = sorted([(r["t_submit"], 1, i) for i, r in enumerate(records)] +
                    [(terminal(r), -1, i) for i, r in enumerate(records)])
    live = set()
    vacancies = deque()
    refills = []
    longest_busy = submitted = 0
    pauses = []
    for stamp, change, i in events:
        if change == 1:
            live.add(i)
            submitted += 1
            if vacancies:
                release, previous = vacancies.popleft()
                refills.append((stamp-release, previous, i))
            if len(live) == 8:
                entered = stamp
        else:
            if len(live) == 8:
                duration = stamp-entered
                longest_busy = max(longest_busy, duration)
                if duration >= 2.5*NS:
                    fields = ("sample_id","page_id","t_submit","t_first_content","t_ready","t_failure","status")
                    pauses.append({"start_ns":entered, "end_ns":stamp, "seconds":duration/NS,
                                   "requests":[{k:records[j][k] for k in fields} for j in sorted(live)],
                                   "bracket_overlapping_gpu_samples":[s for s in gpu if overlaps(s,entered,stamp)]})
            live.remove(i)
            if submitted < len(records):
                vacancies.append((stamp, i))
        assert len(live) <= 8
    ordered = sorted(records, key=terminal)
    gap, left, right = max((terminal(b)-terminal(a),a["sample_id"],b["sample_id"]) for a,b in zip(ordered,ordered[1:]))
    refill, released, following = max(refills)
    return {"peak_in_flight":concurrency(records), "longest_eight_busy_s":longest_busy/NS, "pause_count":len(pauses),
            "longest_terminal_gap_s":gap/NS, "gap_from":left, "gap_to":right,
            "max_refill_ms":refill/1e6, "refill_from":records[released]["sample_id"], "refill_to":records[following]["sample_id"],
            "first_submit_to_first_terminal_s":(terminal(ordered[0])-events[0][0])/NS, "pauses":pauses}


def queue_buckets(path):
    # Preserve the cumulative bucket boundaries that metric_snapshot otherwise aggregates.
    result = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith("vllm:request_queue_time_seconds_bucket{"):
            bound = re.search(r'\ble="([^"]+)"', line)[1]
            result[bound] = result.get(bound,0) + float(line.rsplit(" ",1)[1])
    return result


def capacity(path, start, end):
    a,b = (metric_snapshot(path/f"metrics-{s}.txt") for s in ("before","after"))
    def delta(key):
        return b[key]-a[key] if key in a and key in b else None
    counts = {}
    for stage in ("queue_time","render_duration","prefill_time","decode_time"):
        prefix = "vllm:request_"+stage+"_seconds_"
        n, total = delta(prefix+"count"), delta(prefix+"sum")
        counts[stage] = {"count":n,"sum_s":total,"mean_ms":1000*total/n if n and total is not None else None}
    lo,hi = (queue_buckets(path/f"metrics-{s}.txt") for s in ("before","after"))
    buckets = {k:hi[k]-lo[k] for k in lo if k in hi}
    samples = [s for s in rows(path/"gauge-samples.jsonl") if overlaps(s,start,end)]
    peaks = {}
    sample_counts = {}
    for col,metric in (("kv_fraction","kv_cache_usage_perc"),("running","num_requests_running"),("waiting","num_requests_waiting")):
        key = "vllm:"+metric
        values = [s["values"][key] for s in samples if not s["error"] and s["values"].get(key) is not None]
        sample_counts[col] = len(values)
        peaks["sampled_peak_"+col] = max(values, default=None)
    steps = rows(path/"dispatch.jsonl")
    flat = {**peaks,"preemptions":delta("vllm:num_preemptions_total"),"queue_mean_ms":counts["queue_time"]["mean_ms"],
            "dispatch_peak_requests":max((r["dispatch_requests"] for r in steps),default=None),
            "dispatch_peak_tokens":max((r["dispatch_tokens"] for r in steps),default=None),"steps":len(steps),
            "scheduled_prefill_tokens":sum(r["prefill_tokens"] for r in steps),
            "scheduled_decode_tokens":sum(r["decode_tokens"] for r in steps),"gauge_queries":len(samples)}
    evidence = {"stage_histogram_deltas":counts,"queue_cumulative_buckets_seconds":buckets,
                "dispatch_request_count_distribution":dict(sorted(Counter(r["dispatch_requests"] for r in steps).items())),
                "valid_gauge_samples":sample_counts,"gauge_query_errors":sum(bool(s["error"]) for s in samples),
                "window_ns":[start,end],"gauge_scope":"Queries whose monotonic brackets overlap the client serving window. Missing series have null peaks."}
    return flat,evidence


def inspect(c,plan,job):
    path = c/"runs"/job["id"]
    out = c/"analysis"/path.name
    out.mkdir(parents=True,exist_ok=True)
    record = rows(path/"measured/requests.jsonl")
    items = rows(ROOT/plan["instances"][str(job["pair"])]["file"])
    pages = keyed(rows(DATA/("eval_manifest.jsonl" if job["pair"] else "dev_manifest.jsonl")))
    expected = [{**pages[i["page_id"]],"sample_id":i["instance_id"]} for i in items]
    scored = score(expected,record)
    saved = rows(path/"scores.jsonl")
    stats = summarize(record,scored)
    with (path/"gpu.csv").open(encoding="utf8",newline="") as f:
        gpu = list(csv.DictReader(f))
    start,end = min(r["t_submit"] for r in record),max(terminal(r) for r in record)
    pauses = timeline(record,gpu)
    write(out/"pause-audit.json",pauses)
    observations,capacity_evidence = capacity(path,start,end)
    worker = read(path/"worker.json")
    cache = worker["cache"]
    counters = read(path/"counters-after.json")
    startup = read(path/"startup.json")
    warm = read(path/"warmup-boundaries.json")
    capture = read(path/"capture.json")
    serving = [s for s in gpu if s["query_status"]=="ok" and overlaps(s,start,end)]
    dev = [float(s["memory.used [MiB]"]) for s in serving if s.get("memory.used [MiB]") not in (None,"unknown")]
    case = read(path/"pre-model-config.json")
    final = read(path/"final-worker-config.json")
    identity = [(r["sample_id"],r["page_id"],r["request_sha256"]) for r in record]
    policy = worker["compile"]
    wpre,wpost = (read(path/f"compiler-{p}.json") for p in ("before","after"))
    images = {k:v-wpre["images"].get(k,0) for k,v in wpost["images"].items()}
    logwin = read(path/"measured-log-window.json")
    log = (path/"server.log").read_bytes()
    lines = log[logwin["start_byte"]:logwin["end_byte"]].decode(errors="replace").splitlines()
    cache_log = re.search(rb"GPU KV cache size: ([0-9,]+) tokens",log)
    logged_positions = int(cache_log[1].replace(b",",b"")) if cache_log else None
    notices = [s for s in lines if re.search(r"compil(?:e|ing|ation)|autotun|recompil|graph capture",s,re.I)]
    warm_records = [rows(path/"warmup"/f"c{n}"/"requests.jsonl") for n in (1,4,8)]
    warm_hashes = [[r["request_sha256"] for r in run] for run in warm_records]
    warmup_ok = (all([r["page_id"] for r in run]==plan["warmup"]["samples"] for run in warm_records) and
                 warm_hashes[0]==warm_hashes[1]==warm_hashes[2] and len(warm_hashes[0])==8 and
                 len(set(warm_hashes[0]))==4 and warm_hashes[0][::2]==warm_hashes[0][1::2])
    wire_ok = all(wire(r)[0] if r["status"]!="failed" else (ROOT/r["raw_sse_path"]).is_file() and
                  (ROOT/r["raw_text_path"]).read_bytes().decode().strip()==r["answer"] for r in record)
    checks = {"offered_eight_slots":pauses["peak_in_flight"]==8, "fixed_page_count":len(scored)==len(pages)==(200 if job["pair"] else 20),
              "correct_model_and_residency":worker["version"]=="0.34.0" and
              worker["quantization"]=="fp8" and set(worker["parameter_bytes_by_device"])=={"cuda:0"} and
              worker["checkpoint"].endswith("9cdc6310a8cb770ce18efaf4e9935334512aee45") and any("DeepGemm" in k for k in worker["linear_kernels"]),
              "paired_manifest":identity==[(i["instance_id"],i["page_id"],i["request_sha256"]) for i in items],
              "actual_body_bytes":all(file_hash(ROOT/r["request_path"])==r["request_sha256"] for r in record),
              "wire_and_clocks":wire_ok and all(valid_request_clock(r) for r in record),
              "original_scorer":scored==[{k:v for k,v in s.items() if k not in ("page_id","pass_index")} for s in saved] and stats==read(path/"summary.json"),
              "fixed_warmup":warmup_ok and [w["concurrency"] for w in warm]==[1,4,8] and [concurrency(w) for w in warm_records]==[1,4,8],
              "owned":startup["process_group"]==read(path/"cleanup.json")["owned_process_group"],
              "scheduler":worker["scheduler"]["max_num_seqs"]==8 and worker["scheduler"]["max_num_batched_tokens"]==2048 and worker["scheduler"]["async_scheduling"],
              "kv":cache["kv_cache_memory_bytes"]==BUDGET[job["arm"]] and cache["num_gpu_blocks"]>0 and cache["block_size"]==64 and
              cache["cache_dtype"]=="bfloat16" and not cache["enable_prefix_caching"] and
              logged_positions in (None,cache["num_gpu_blocks"]*cache["block_size"]),
              "contexts_and_graphs":all(config["model_config"]["max_model_len"]==1152 and not config["compilation_config"]["compile_mm_encoder"]
                  and not config["compilation_config"]["cudagraph_mm_encoder"] and config["compilation_config"]["compile_ranges_endpoints"]==[8192]
                  for config in (case,final)) and policy["prefill_cudagraph_capture_token_sizes"]==[1,2,4,8] and
                  policy["cudagraph_mode"]=="FULL_AND_PIECEWISE" and policy["decode_cudagraph_capture_request_sizes"]==list(range(1,9)),
              "no_profiler":"--profiler-config" not in read(path/"launch.json")["argv"],
              "actual_request_contract":all(r["output_cap"]==64 and (r["status"]!="completed" or r["prompt_tokens"]==i["expected_prompt_tokens"])
                                           for r,i in zip(record,items))}
    result={"run":path.name,"arm":job["arm"],"pair":job["pair"],**{k:v for k,v in stats.items() if k!="failure_durations_s"},
            "KV_MiB":cache["kv_cache_memory_bytes"]/MIB,"KV_blocks":cache["num_gpu_blocks"],"block_size":cache["block_size"],
            "nominal_positions":cache["num_gpu_blocks"]*cache["block_size"],"null_blocks":1,
            "usable_positions":(cache["num_gpu_blocks"]-1)*cache["block_size"],"KV_dtype":cache["cache_dtype"],"layout":cache["kv_cache_layout"],
            "model_load_MiB":worker["model_memory_usage_bytes"]/MIB,"peak_worker_MiB":counters["peak_allocated_bytes"]/MIB,
            "allocated_end_MiB":counters["allocated_bytes"]/MIB,"reserved_end_MiB":counters["reserved_bytes"]/MIB,
            "peak_device_serving_MiB":max(dev,default=None),"gpu_serving_samples":len(serving),"startup_s":startup["duration_ns"]/NS,
            "warmup_s":sum((w["end"]["monotonic_ns"]-w["start"]["monotonic_ns"])/NS for w in warm),"capture_s":capture["duration_ns"]/NS,
            "actual_images":images.get("executed_image_items"),"measured_compiler_notices":len(notices),**observations,
            **{k:pauses[k] for k in ("peak_in_flight","longest_eight_busy_s","pause_count","longest_terminal_gap_s","max_refill_ms")}}
    write(out/"inspection.json",{"checks":checks,"metrics":result,"instance_id":case["instance_id"],"capacity":capacity_evidence,
            "images":images,"engine_logged_capacity_positions":logged_positions,"measured_compiler_notices":notices,"failure_durations_s":stats["failure_durations_s"],
            "warmup_body_hashes":warm_hashes,"evidence":rel(path)})
    return result,checks,[{**s,"sample_id":i["page_id"]} for s,i in zip(scored,items,strict=True)]


def pair_audit(c, jobs, name):
    paths = [c/"runs"/next(j["id"] for j in jobs if j["arm"]==arm) for arm in ARMS]
    requests = [rows(p/"measured/requests.jsonl") for p in paths]
    warm = [[rows(p/"warmup"/f"c{n}"/"requests.jsonl") for n in (1,4,8)] for p in paths]

    def ids(records):
        return [(r["sample_id"],r["request_sha256"],r["page_id"]) for r in records]

    def fields(x,y):
        return {k:{"K0":d["Q1"],"K1":d["P1"]} for k,d in differences(x,y).items()}

    launches = [read(p/"launch.json") for p in paths]
    argv = [normalized_argv(v["argv"]) for v in launches]
    normalized = [list(args) for args in argv]
    for arm,args in zip(ARMS,normalized,strict=True):
        index = args.index("--kv-cache-memory-bytes")+1
        assert int(args[index]) == BUDGET[arm]
        args[index] = "<arm KV budget>"
    checks = {"equal_measured_order_and_bytes":ids(requests[0])==ids(requests[1]),
              "equal_warmup_order_and_bytes":all(ids(a)==ids(b) for a,b in zip(*warm,strict=True)),
              "equal_launch_except_budget_and_port":normalized[0]==normalized[1],
              "same_package_lock":file_hash(paths[0]/"packages.txt")==file_hash(paths[1]/"packages.txt")}
    allowed = {"cache_config.kv_cache_memory_bytes","cache_config.num_gpu_blocks","cache_config.kv_cache_size_tokens",
               "cache_config.kv_cache_max_concurrency","instance_id","compilation_config.compilation_time",
               "cache.kv_cache_memory_bytes","cache.num_gpu_blocks"}
    diffs = {}
    unexpected = []
    for filename in ("pre-model-config.json","resolved-config.json","final-worker-config.json","controls.json"):
        d = fields(*(read(p/filename) for p in paths))
        diffs[filename] = d
        for k,v in d.items():
            if k in allowed:
                continue
            if k=="quant_config" and len({re.sub(r" at 0x[0-9a-f]+","",str(obj)) for obj in v.values()})==1:
                continue
            unexpected.append([filename,k])
    checks["only_treatment_or_runtime_differences"] = not unexpected
    layers = ("checkpoint","runner","version","attention_backends","quantization","linear_methods","linear_kernels",
              "parameter_bytes_by_device","dtype","compile","scheduler","mm","offload")
    workers = [read(p/"worker.json") for p in paths]
    checks["common_worker_controls_and_residency"] = all(workers[0][k]==workers[1][k] for k in layers)
    full_launch_diff = fields(launches[0],launches[1])
    write(c/"analysis"/f"resolved-{name}-diff.json",{"checks":checks,"passed":all(checks.values()),"runs":[p.name for p in paths],
          "actual_launch_diff":full_launch_diff,"resolved_diff":diffs,"unknown_differences":unexpected,
          "scope":"Resolved KV budget and derived capacity may differ. Fresh instance IDs, object addresses and observed compile times are run-specific."})
    return checks


def make_pair_row(k0,k1,order,ci):
    row = {"pair":k0["pair"],"order":order,"ratio":k1["completed_per_s"]/k0["completed_per_s"] if k0["completed_per_s"] else None}
    for k in k0:
        if k in ("run","arm","pair","layout","KV_dtype"):
            continue
        a,b = k0[k],k1[k]
        row.update({"K0_"+k:a,"K1_"+k:b,"delta_"+k:b-a if a is not None and b is not None else None})
    for k in ("em","anls"):
        row[k+"_ci95_lo"],row[k+"_ci95_hi"] = ci[k+"_ci95"]
    return row


def analyze(c,stage):
    if stage not in ("dev","primary"):
        raise ValueError("Use dev or primary")
    plan = read(c/"plan.json")
    jobs = [j for j in plan["jobs"] if bool(j["pair"])==(stage=="primary")]
    out = c/"analysis"
    by_pair = {}
    scores = {a:[] for a in ARMS}
    inspections = []
    checks = {}
    ids = set()
    for j in jobs:
        flat,run_checks,s = inspect(c,plan,j)
        checks[j["id"]] = run_checks
        inspections.append(flat)
        scores[j["arm"]].append(s)
        by_pair.setdefault(j["pair"],{})[j["arm"]] = flat
        ids.add(read(c/"runs"/j["id"]/"pre-model-config.json")["instance_id"])
    checks["fresh_processes"] = {"one_per_job":len(ids)==len(jobs)}
    for p in by_pair:
        checks[f"pair-{p}"] = pair_audit(c,[j for j in jobs if j["pair"]==p],f"pair-{p}" if p else "dev")
    passed = all(all(x.values()) for x in checks.values())
    if stage=="dev":
        csv_file(out/"development-runs.csv",inspections)
        write(out/"development-gate.json",{"passed":passed,"checks":checks,"runs":inspections,
              "quality_rule":"Development checks config, ownership, clocks, body pairing and scoring. It has no point-quality threshold."})
        if not passed:
            raise ValueError("Inspect analysis/development-gate.json for failed development checks")
        return
    csv_file(out/"per-run.csv",inspections)
    write(out/"primary-audit.json",{"passed":passed,"checks":checks})
    if not passed:
        raise ValueError("Primary campaign audit found a difference; inspect analysis/primary-audit.json")
    pages,point = paired_scores(scores["K0"],scores["K1"])
    assert point["unique_pages"]==200 and point["groups"]==171
    jsonl(out/"paired-pages.jsonl",pages)
    bootstrap = {"pooled":point}
    pairs = []
    for p in sorted(by_pair):
        _,ci = paired_scores([scores["K0"][p-1]],[scores["K1"][p-1]])
        bootstrap["pair_"+str(p)] = ci
        pairs.append(make_pair_row(by_pair[p]["K0"],by_pair[p]["K1"]," then ".join(j["arm"] for j in jobs if j["pair"]==p),ci))
    pooled = {}
    for arm in ARMS:
        maps = [keyed(r) for r in scores[arm]]
        pooled[arm] = {k:mean(mean(m[p][k] for m in maps) for p in sorted(maps[0])) for k in METRICS}
        pooled[arm].update({k:sum(r[k] for r in inspections if r["arm"]==arm) for k in ("failures","truncations")})
    quality = {**point,"pooled":pooled,"passed":gate(pooled["K0"],pooled["K1"],plan["guardrail"]),
               "guardrail":plan["guardrail"],"observations_per_page_per_arm":3}
    write(out/"document-bootstrap.json",bootstrap)
    write(out/"quality.json",quality)
    csv_file(out/"paired.csv",pairs)
    ratios = [p["ratio"] for p in pairs]
    write(out/"comparison.json",{"geometric_mean":geometric_mean(ratios) if all(r is not None and r>0 for r in ratios) else None,
          "pairs":pairs,"quality":quality,"measured":sum(r["attempted"] for r in inspections)})
    talk_keys = ("pair","order","K0_completed_per_s","K1_completed_per_s","ratio","K0_p95_ready_s","K1_p95_ready_s",
                 "K0_queue_mean_ms","K1_queue_mean_ms","K0_preemptions","K1_preemptions","K0_pause_count","K1_pause_count")
    csv_file(out/"talk-table.csv",[{"weights":"Q1 FP8","KV_dtype":"BF16","C":8,"K0_MiB":768,"K1_MiB":1536,
                                  **{k:r[k] for k in talk_keys}} for r in pairs])


if __name__=="__main__":
    analyze(Path(sys.argv[1]).resolve(),sys.argv[2])
