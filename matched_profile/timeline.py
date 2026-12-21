"""Attribute real CUDA activities by CUPTI launch correlation on the worker trace."""
import csv
import gzip
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict

from bench.files import file_hash, rel


BATCH = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
ENCODER = "docvqa.encoder_including_input_transfers"
DEVICE = {"kernel", "gpu_memcpy", "gpu_memset"}


def save_csv(path, records, fields=None):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields or list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def union_us(intervals):
    """Return non-overlapping duration across streams. Kineto Chrome intervals are in us."""
    total, end = 0., float("-inf")
    for lo, hi in sorted(intervals):
        if hi < lo:
            raise ValueError("Negative device interval")
        total += max(0., hi - max(lo, end))
        end = max(end, hi)
    return total


def family(name):
    n = name.lower()
    if "deep_gemm::sm120_fp8_fp4_gemm" in n:
        return "DeepGEMM FP8 GEMM"
    if "deep_gemm::sm120_split_k_reduce" in n:
        return "DeepGEMM split-K reduction"
    if ("gemm" in n or "gemvx" in n or "gemv" in n) and ("bf16" in n or "bfloat16" in n):
        return "BF16 GEMM/GEMV"
    if "flash_fwd" in n or "flash_attn" in n:
        return "FlashAttention"
    if "quant" in n and ("fp8" in n or "float8" in n or "group_quant_8bit" in n):
        return "FP8 quantization/fusions"
    return "other kernels"


def scope_index(scopes):
    per_thread = defaultdict(list)
    for e in scopes:
        per_thread[(e["pid"], e["tid"])].append(e)
    index = {}
    for thread, events in per_thread.items():
        events.sort(key=lambda e: e["ts"])
        index[thread] = ([e["ts"] for e in events], events)
    return index


def owner(index, api):
    times, scopes = index.get((api["pid"], api["tid"]), ([], []))
    pos = bisect_right(times, api["ts"]) - 1
    if pos >= 0 and api["ts"] < scopes[pos]["ts"] + scopes[pos]["dur"]:
        return scopes[pos]
    return None


def trace_clock(path, data, boundaries, requests):
    span, = [e for e in data["traceEvents"] if e.get("ph") == "X" and e.get("cat") == "Trace"]
    base = int(data["baseTimeNanoseconds"])
    offsets = {name: a["realtime_ns"] - a["monotonic_ns"] for name,a in boundaries.items()}
    # The stop ACK follows trace export, sometimes several seconds after all work.
    # Bound serving clocks using anchors that enclose the HTTP interval. Keep the
    # post-flush reading as a separate observation rather than extrapolating it back.
    serving = [offsets[k] for k in ("after_warmup","start_profile_sent","start_profile_ack",
                                     "before_replay","after_replay_and_buffered_writes","stop_profile_sent")]
    bracket = max(a["read_bracket_ns"] for k,a in boundaries.items() if k != "stop_profile_ack")
    start = base + round(span["ts"] * 1000)
    end = base + round((span["ts"] + span["dur"]) * 1000)
    submit = min(r["t_submit"] for r in requests)
    terminal = max(r["t_ready"] or r["t_failure"] for r in requests)
    return {"path": rel(path), "sha256": file_hash(path), "trace_id": data.get("trace_id"),
            "baseTimeNanoseconds": base, "chrome_interval_unit": "us", "displayTimeUnit": data.get("displayTimeUnit"),
            "trace_start_epoch_ns": start, "trace_end_epoch_ns": end,
            "realtime_minus_monotonic_ns_by_boundary": offsets,
            "client_clock_offset_spread_ns": max(serving) - min(serving), "max_anchor_read_bracket_ns": bracket,
            "post_flush_offset_change_ns": offsets["stop_profile_ack"] - offsets["stop_profile_sent"],
            "start_margin_ms": (submit + min(serving) - bracket - start) / 1e6,
            "end_margin_ms": (end - terminal - max(serving) - bracket) / 1e6,
            "encloses_all_client_lifetimes": start <= submit + min(serving) - bracket and end >= terminal + max(serving) + bracket}


def analyze_trace(path, boundaries, requests, dest):
    worker_files = list((path / "traces").glob("rank0.*.pt.trace.json.gz"))
    frontend_files = list((path / "traces").glob("*.async_llm.*.pt.trace.json.gz"))
    if len(worker_files) != 1 or len(frontend_files) != 1:
        raise ValueError(f"Incomplete profiler export in {path}: {len(worker_files)} rank-zero and {len(frontend_files)} frontend traces")
    worker_path, front_path = worker_files[0], frontend_files[0]
    with gzip.open(worker_path, "rt") as f:
        worker = json.load(f)
    with gzip.open(front_path, "rt") as f:
        front = json.load(f)
    clocks = {"worker": trace_clock(worker_path, worker, boundaries, requests),
              "frontend": trace_clock(front_path, front, boundaries, requests)}
    events = [e for e in worker["traceEvents"] if e.get("ph") == "X"]
    annotations = [e for e in events if e.get("cat") == "user_annotation"]
    scopes = sorted((e for e in annotations if BATCH.fullmatch(e["name"])), key=lambda e: e["ts"])
    encoders = [e for e in annotations if e["name"] == ENCODER]
    batch_index, encoder_index = scope_index(scopes), scope_index(encoders)
    batches = {}
    for index, e in enumerate(scopes, 1):
        context, prompt, generation, decode = map(int, BATCH.fullmatch(e["name"]).groups())
        phase = "mixed" if context and generation else "prefill" if context else "decode" if generation else "empty"
        e["batch"] = index
        batches[index] = {"batch": index, "phase": phase, "context_requests": context, "context_tokens": prompt,
                          "decode_requests": generation, "decode_tokens": decode, "cpu_scope_start_us": e["ts"],
                          "cpu_scope_duration_us": e["dur"], "device_events": 0, "device_sum_us": 0.,
                          "device_union_us": 0., "device_intervals": []}
    ownership = defaultdict(set)
    api_launches = []
    for e in events:
        if e.get("cat") not in ("cuda_runtime", "cuda_driver"):
            continue
        corr = e.get("args", {}).get("correlation")
        if corr is None:
            continue
        b = owner(batch_index, e)
        ownership[corr].add((b["batch"] if b else 0, bool(owner(encoder_index, e))))
        if "launch" in e["name"].lower():
            api_launches.append(e)
    intervals, sums, counts = [], Counter(), Counter()
    kernel_details, copies = defaultdict(lambda: [0, 0.]), Counter()
    graph_events = matched_events = outside_events = 0
    activities = [e for e in events if e.get("cat") in DEVICE and e.get("args", {}).get("device") == 0]
    if not activities or not scopes:
        raise ValueError(f"Missing worker execution scopes or CUDA device activities in {path}")
    device_origin = min(e["ts"] for e in activities)
    for e in activities:
        cat = e.get("cat")
        args = e["args"]
        targets = ownership.get(args.get("correlation"), set())
        index, in_encoder = next(iter(targets)) if len(targets) == 1 else (0, False)
        matched_events += int(len(targets) == 1)
        b = batches.get(index)
        phase = b["phase"] if b else "unattributed"
        scope = "encoder" if in_encoder else "nonencoder forward" if b else "unattributed"
        graph = bool(args.get("graph id", 0))
        graph_events += int(graph)
        outside_events += int(not b and not in_encoder)
        duration = e["dur"]
        offset = e["ts"] - device_origin
        interval = (offset, offset + duration)
        intervals.append(interval)
        if b:
            b["device_events"] += 1
            b["device_sum_us"] += duration
            b["device_intervals"].append(interval)
        tag = family(e["name"]) if cat == "kernel" else cat
        key = (cat, scope, phase, tag, graph, e["name"])
        kernel_details[key][0] += 1
        kernel_details[key][1] += duration
        labels = ["all device activities", cat, f"device in {phase} batches"]
        if cat == "kernel":
            labels.append(f"{scope} kernels")
            labels.append(f"{scope} / {tag}")
        if cat == "gpu_memcpy":
            direction = e["name"].split(" (")[0]
            labels.append(direction)
            copies[direction] += args.get("bytes", 0)
        if graph:
            labels.append("graph-node activities")
        for label in labels:
            counts[label] += 1
            sums[label] += duration
    for b in batches.values():
        b["device_union_us"] = union_us(b.pop("device_intervals"))
    save_csv(dest / "batches.csv", list(batches.values()))
    details = [{"activity": k[0], "scope": k[1], "batch_phase": k[2], "family": k[3], "graph_node": k[4],
                "trace_name": k[5], "count": v[0], "sum_activity_ms": v[1]/1000} for k, v in sorted(kernel_details.items())]
    save_csv(dest / "device-activities.csv", details)
    span = max(hi for _, hi in intervals) - min(lo for lo, _ in intervals)
    covered = union_us(intervals)
    # Measure gaps between unioned spans, independent of the number of overlapping streams.
    gaps, last = [], None
    for lo, hi in sorted(intervals):
        if last is not None and lo > last:
            gaps.append(lo - last)
        last = hi if last is None else max(hi, last)
    launch_starts = sorted(e["ts"] for e in api_launches)
    launch_gaps = [y-x for x, y in zip(launch_starts, launch_starts[1:])]
    phases = {}
    for phase in ("prefill", "mixed", "decode", "empty"):
        bs = [b for b in batches.values() if b["phase"] == phase]
        phases[phase] = {"batches": len(bs), "context_tokens": sum(b["context_tokens"] for b in bs),
                         "decode_tokens": sum(b["decode_tokens"] for b in bs)}
    front_ops = Counter(e["name"] for e in front["traceEvents"] if e.get("ph") == "X" and e.get("cat") in ("cpu_op","user_annotation"))
    compile_re = re.compile(r"(?:_compile\.compile_inner|compile_fx_inner|triton.*autotun|cudaGraphInstantiate|cuGraphInstantiate|cudaStreamBeginCapture|cuStreamBeginCapture)", re.I)
    return {"clocks": clocks, "frontend_operator_counts": dict(front_ops), "phase_counts": phases,
            "worker_summed_ms": {k: v / 1000 for k, v in sums.items()}, "activity_counts": dict(counts),
            "device_events_with_unambiguous_launch": matched_events, "device_events_without_batch_or_encoder": outside_events,
            "graph_node_events": graph_events, "cpu_encoder_scopes": len(encoders), "copy_bytes": dict(copies),
            "first_to_last_device_ms": span/1000, "device_union_ms": covered/1000, "no_recorded_device_activity_ms": (span-covered)/1000,
            "largest_observed_gap_ms": max(gaps, default=0)/1000, "gap_count": len(gaps),
            "host_launch_api_count": len(api_launches), "largest_worker_launch_start_gap_ms": max(launch_gaps, default=0)/1000,
            "compile_or_capture_trace_events": dict(Counter(e["name"] for e in events if compile_re.search(e["name"])))}
