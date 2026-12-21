"""Report a saved diagnostic campaign. This module never starts a model server."""
import base64
import json
import re
from collections import Counter
from pathlib import Path

from bench.analysis import summarize
from bench.files import DATA, ROOT, digest, file_hash, jsonl, keyed, read, rel, rows, write
from bench.inputs import message
from bench.report_parts import metric_snapshot
from bench.score import score
from .plan import normalized_argv
from .timeline import analyze_trace, save_csv


def wire(record):
    frames = [line[5:].strip() for line in (ROOT / record["raw_sse_path"]).read_bytes().splitlines() if line.startswith(b"data:")]
    messages = [json.loads(f) for f in frames if f != b"[DONE]"]
    text = "".join(c.get("delta", {}).get("content") or "" for f in messages for c in f.get("choices", []))
    usage = next((f["usage"] for f in reversed(messages) if f.get("usage")), {})
    finish = next((c["finish_reason"] for f in reversed(messages) for c in f.get("choices", []) if c.get("finish_reason")), None)
    visual = (usage.get("prompt_tokens_details") or {}).get("multimodal_tokens", {}).get("image")
    valid = (text.encode() == (ROOT / record["raw_text_path"]).read_bytes() and text.strip() == record["answer"]
             and finish == record["finish_reason"] and usage.get("prompt_tokens") == record["prompt_tokens"]
             and usage.get("completion_tokens") == record["output_tokens"])
    if record["status"] == "completed":
        valid = valid and bool(frames) and frames[-1] == b"[DONE]" and bool(text.strip())
    return valid, visual, next((f["id"] for f in messages if "id" in f), None)


def concurrency(records):
    events = [(r["t_submit"], 1) for r in records] + [(r["t_ready"] or r["t_failure"], -1) for r in records]
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(active, peak)
    return peak


def payload_matches(item, page, contract):
    raw = (ROOT / item["request_path"]).read_bytes()
    body = json.loads(raw)
    image = body["messages"][0]["content"][0]
    mime, encoded = image["image_url"]["url"].split(",", 1)
    expected = {"model": contract["alias"], "messages": message(page["question"], contract, image),
                **contract["generation"], "stream": True, "stream_options": {"include_usage": True}}
    return (body == expected and digest(raw) == item["request_sha256"]
            and mime == "data:" + page["mime"] + ";base64"
            and digest(base64.b64decode(encoded, validate=True)) == item["image_sha256"] == file_hash(ROOT / item["image_path"]))


def valid_request_clock(record):
    if record["status"] != "completed":
        return record["t_failure"] is not None and record["t_failure"] >= record["t_submit"]
    times = [record[k] for k in ("t_submit", "t_first_content", "t_response_end", "t_ready")]
    return None not in times and times == sorted(times)


def audit_job(campaign, job, plan, expected, paired):
    path = campaign / "runs" / job["run"]
    mode, arm = job["profile"], job["condition"]
    proto, launch, worker = (read(path / n) for n in ("protocol.json", "launch.json", "worker.json"))
    records = rows(path / "measured/requests.jsonl")
    wanted = plan["request_order"]
    identity = plan["arms"][arm]
    before, after = (read(path / f"counters-{x}.json") for x in ("before", "after"))
    bounds = read(path / "boundaries.json")
    checks = {"job_identity": all(proto[k] == job[k] for k in ("run","profile","condition")),
              "frozen_order": proto["sample_order"] == wanted == [r["sample_id"] for r in records],
              "fixed_initial_concurrency": proto["concurrency"] == plan["concurrency"] == concurrency(records),
              "warmup_protocol": proto["warmup"] == plan["warmup"],
              "actual_launch": normalized_argv(launch["argv"]) == identity["profile_argv" if mode else "base_argv"],
              "resolved_common_controls": read(path / "controls.json") == plan["common_controls"],
              "checkpoint_and_worker": launch["revision"] == identity["revision"] and worker["checkpoint"] == identity["checkpoint"]
                   and all(worker[k] == v for k, v in identity["worker_identity"].items()),
              "same_build": file_hash(path / "packages.txt") == plan["packages_sha256"]
                   and read(path / "environment.json")["code"]["sha256"] == plan["benchmark_source_sha256"],
              "owned_cleanup": read(path / "startup.json")["process_group"] == read(path / "cleanup.json")["owned_process_group"],
              "archived_outcome": read(path / "outcome.json")["state"] == "measured"}
    for c in plan["warmup"]["concurrencies"]:
        warm = rows(path / "warmup" / f"c{c}" / "requests.jsonl")
        checks[f"warmup_C{c}"] = (concurrency(warm) == c and [r["sample_id"] for r in warm] == plan["warmup"]["samples"]
             and all(r["request_sha256"] == expected[r["sample_id"]]["request_sha256"] and r["status"] == "completed" for r in warm)
             and max(r["t_ready"] for r in warm) < bounds["after_warmup"]["monotonic_ns"])
    input_checks, output_checks = [], []
    for r in records:
        sample = r["sample_id"]
        x = expected[sample]
        valid, visual, server_id = wire(r)
        proc = x["processor"]
        input_checks.append(all(r[k] == x[k] for k in ("request_sha256","request_path","image_sha256","question_sha256"))
                            and r["offline_grid_thw"] == proc["grid_thw"] and r["processed_size"] == proc["processed_size"]
                            and r["original_size"] == [x["width"], x["height"]] and r["output_cap"] == plan["request_contract"]["generation"]["max_tokens"]
                            and r["prompt_tokens"] == proc["prompt_tokens"] and (not mode or visual == proc["visual_tokens"]))
        output_checks.append(valid)
        paired[sample][job["run"]] = {**{k: r[k] for k in ("request_sha256","status","finish_reason","output_tokens","prompt_tokens",
                                        "t_submit","t_first_content","t_response_end","t_ready","t_failure","answer","raw_sse_path","raw_text_path")},
                                      "server_request_id": server_id, "server_visual_tokens": visual}
    checks.update(canonical_inputs_and_prompt_usage=all(input_checks), raw_sse_and_answers=all(output_checks),
                  ordered_client_clocks=all(valid_request_clock(r) for r in records))
    gridlist = after["observed_grids"][len(before["observed_grids"]):]
    enc_ms = after["profile_encoder_including_transfers_ms"][len(before["profile_encoder_including_transfers_ms"]):]
    checks["observer_mode"] = (len(gridlist) == len(records) and bool(enc_ms)) if mode else (
        not gridlist and not enc_ms and not (path / "traces").exists() and "start_profile_sent" not in bounds)
    if mode:
        checks["server_grid_multiset"] = Counter(tuple(g["grid_thw"]) for g in gridlist) == Counter(tuple(expected[k]["processor"]["grid_thw"]) for k in wanted)
        checks["profiler_brackets_all_requests"] = (bounds["start_profile_ack"]["monotonic_ns"] <= min(r["t_submit"] for r in records)
               and max(r["t_ready"] or r["t_failure"] for r in records) <= bounds["stop_profile_sent"]["monotonic_ns"])
    dev = keyed(rows(DATA / "dev_manifest.jsonl"))
    scores = score([dev[k] for k in wanted], records)
    s = summarize(records, scores)
    checks["scores_and_clock_summary"] = rows(path / "scores.jsonl") == scores and read(path / "summary.json") == s
    old, new = (metric_snapshot(path / f"metrics-{name}.txt") for name in ("before", "after"))
    server_means = {}
    for name in ("request_queue_time", "request_render_duration", "request_prefill_time", "request_decode_time", "time_to_first_token"):
        key = "vllm:" + name + "_seconds_"
        count = new.get(key + "count", 0) - old.get(key + "count", 0)
        if count:
            server_means[name] = {"count": count, "mean_ms": 1000 * (new[key+"sum"]-old.get(key+"sum",0)) / count}
    log = (path / "server.log").read_bytes()
    window = read(path / "measured-log-window.json")
    selected_log = log[window["start_byte"]:window["end_byte"]].decode(errors="replace")
    notices = [line for line in selected_log.splitlines() if re.search(r"compil|autotun|\bjit\b|graph captur|graph[ _-]?break", line, re.I)]
    dest = campaign / "analysis" / job["run"]
    dest.mkdir(parents=True, exist_ok=True)
    trace = analyze_trace(path, bounds, records, dest) if mode else None
    if trace:
        checks["worker_trace_encloses_requests"] = trace["clocks"]["worker"]["encloses_all_client_lifetimes"]
        checks["frontend_trace_encloses_requests"] = trace["clocks"]["frontend"]["encloses_all_client_lifetimes"]
        checks["trace_prompt_token_coverage"] = sum(v["context_tokens"] for v in trace["phase_counts"].values()) == s["prompt_tokens"]
        checks["cuda_graph_replay_observed"] = trace["graph_node_events"] > 0
        checks["disjoint_timeline_arithmetic"] = (0 < trace["device_union_ms"] <= trace["first_to_last_device_ms"] + 1e-6
             and trace["device_union_ms"] <= trace["worker_summed_ms"]["all device activities"] + 1e-6
             and abs(trace["first_to_last_device_ms"] - trace["device_union_ms"] - trace["no_recorded_device_activity_ms"]) < 1e-6)
    for entry in scores:
        paired[entry["sample_id"]][job["run"]].update(outcome_anls=entry["outcome_anls"], outcome_em=entry["outcome_em"])
    result = {"condition": arm, "profile": mode, "run": job["run"], "checks": checks, "summary": s,
              "terminal_reasons": dict(Counter(r["finish_reason"] for r in records)), "server_request_means": server_means,
              "observed_grids": gridlist, "encoder_stream_event_ms": enc_ms, "measured_log_notices": notices,
              "gpu_before": read(path / "environment.json")["gpu_before"], "worker_identity": identity["worker_identity"],
              "profiler_flush_s": (bounds["stop_profile_ack"]["monotonic_ns"] - bounds["stop_profile_sent"]["monotonic_ns"])/1e9 if mode else None,
              "trace": trace}
    write(dest / "summary.json", result)
    return result


def activity_rows(result):
    records = []
    s = result["summary"]
    def add(domain, metric, value, unit, count, scope):
        records.append({"run": result["run"], "condition": result["condition"], "profiler": result["profile"],
                        "time_class": domain, "metric": metric, "value": value, "unit": unit, "count": count, "scope_and_coverage": scope})
    add("client elapsed", "makespan", s["makespan_s"], "s", s["attempted"], "First submit to last terminal, four concurrent slots")
    for metric in ("first","http","ready"):
        for p in (50,95):
            add("client elapsed", f"p{p} {metric}", 1000*s[f"p{p}_{metric}_s"], "ms", s["completed"], "Percentile of completed request lifetimes")
    for key, unit in (("completed_per_s","requests/s"),("prompt_tokens","tokens"),("output_tokens","tokens"),
                      ("outcome_anls","score"),("outcome_em","fraction"),("failures","requests"),("truncations","requests")):
        add("workload outcome", key, s[key], unit, s["expected"], "Complete fixed manifest")
    for key, data in result["server_request_means"].items():
        add("server elapsed", key, data["mean_ms"], "ms", int(data["count"]), "Mean over server histogram delta; request intervals can overlap")
    t = result["trace"]
    if not t:
        return records
    for k, v in sorted(t["worker_summed_ms"].items()):
        add("device activity sum", k, v, "ms", t["activity_counts"][k], "Rank-0 GPU device 0; categories and streams may overlap")
    # Emit explicit zeroes for comparable kernel families absent from one arm.
    for key in ("nonencoder forward / BF16 GEMM/GEMV","nonencoder forward / DeepGEMM FP8 GEMM",
                "nonencoder forward / DeepGEMM split-K reduction","nonencoder forward / FP8 quantization/fusions"):
        if key not in t["worker_summed_ms"]:
            add("device activity sum", key, 0, "ms", 0, "No matching device event in this launch scope")
    n = t["activity_counts"]["all device activities"]
    for key in ("first_to_last_device_ms", "device_union_ms", "no_recorded_device_activity_ms", "largest_observed_gap_ms"):
        add("device timeline", key, t[key], "ms", n, "Union across streams inside first-to-last recorded CUDA activity")
    add("host timeline", "largest worker launch-start gap", t["largest_worker_launch_start_gap_ms"], "ms",
        t["host_launch_api_count"], "CUDA runtime/driver launch call starts inside rank-0 trace; replay may launch many kernels")
    for direction, size in t["copy_bytes"].items():
        add("device traffic", direction, size, "bytes", t["activity_counts"][direction], "CUPTI memcpy activities")
    enc = result["encoder_stream_event_ms"]
    add("stream elapsed", "encoder including transfers", sum(enc), "ms", len(enc), "Sum of per-call CUDA-event intervals, includes intervening gaps")
    for phase, metrics in t["phase_counts"].items():
        for k, value in metrics.items():
            add("scheduler", f"{phase} {k}", value, "batches" if k=="batches" else "tokens", metrics["batches"], "Worker's native execution scopes")
    return records


def report_campaign(campaign):
    meta, plan = read(campaign / "campaign.json"), read(campaign / "plan.json")
    if file_hash(campaign / "plan.json") != meta["plan_sha256"] or file_hash(campaign / "requests.jsonl") != plan["request_manifest_sha256"]:
        raise ValueError("Campaign plan or request manifest does not match its seal")
    expected = keyed(rows(campaign / "requests.jsonl"))
    dev = keyed(rows(DATA / "dev_manifest.jsonl"))
    paired = {k: {"sample_id": k} for k in expected}
    out = campaign / "analysis"
    out.mkdir(exist_ok=True)
    checks = {"plan_order_and_four_distinct_jobs": [{k: j[k] for k in ("condition","profile")} for j in meta["jobs"]] == plan["jobs"]
              and len({j["run"] for j in meta["jobs"]}) == 4,
              "canonical_source_hashes": all(payload_matches(r, dev[k], plan["request_contract"]) for k, r in expected.items()),
              "archived_evidence_preserved": read(campaign / "preservation.json")["passed"],
              "outside_confirmation_aggregation": all(not (ROOT / "artifacts/runs" / j["run"]).exists() for j in meta["jobs"])}
    archived = rows(ROOT / "artifacts/analysis/runs.jsonl")
    confirmation = [r for r in archived if r["stage"] == "confirm"]
    checks["headline_run_ids_and_accounting"] = (len(confirmation) == 9 and sum(r["attempted"] for r in confirmation) == 1800
          and not ({Path(r["run"]).name for r in archived} & {j["run"] for j in meta["jobs"]}))
    results = [audit_job(campaign, j, plan, expected, paired) for j in meta["jobs"]]
    for r in results:
        checks.update({r["run"] + "/" + k: v for k,v in r["checks"].items()})
    audit = {"campaign": campaign.name, "plan_sha256": meta["plan_sha256"], "passed": all(checks.values()),
             "analysis_source_sha256": {f: file_hash(Path(__file__).parent / f) for f in ("analysis.py","timeline.py","report.py")},
             "checks": checks, "expected_requests_per_job": len(expected), "initial_concurrency": plan["concurrency"],
             "common_controls": plan["common_controls"], "profile_settings": plan["profile"], "warmup": plan["warmup"],
             "intentional_differences": {arm: {k: a[k] for k in ("model","revision","worker_identity")} for arm,a in plan["arms"].items()},
             "per_job": {r["run"]: {"summary":r["summary"],"trace_clock_coverage":r["trace"]["clocks"] if r["trace"] else None} for r in results},
             "coverage_limits": ["Server CPU image-only spans are unresolved. Render timing has a broader boundary.",
                 "The common input order and concurrency allow different realized batches and arrival times.",
                 "Encoder grid comparison is a multiset; the profiled SSE streams also report visual-token usage per request.",
                 "Kernel sums may overlap. GPU launch attribution is at batch or encoder scope; individual requests share batches.",
                 "No recorded device activity describes the worker trace only. Desktop GPU work is outside that trace."]}
    write(out / "pairing-audit.json", audit)
    jsonl(out / "paired-requests.jsonl", paired.values())
    save_csv(out / "activity.csv", [row for r in results for row in activity_rows(r)])
    from .report import render
    render(campaign, results, audit)
    print(f"Pairing checks: {sum(checks.values())}/{len(checks)}. Evidence at {rel(out)}", flush=True)
    if not audit["passed"]:
        raise ValueError("Some pairing or coverage checks failed. See pairing-audit.json.")
