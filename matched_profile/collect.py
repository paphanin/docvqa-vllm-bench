"""Collect four fresh jobs using the original server, warm-up, client and scorer."""
import asyncio
import os
import shutil
import signal
import time
import traceback
import uuid
from datetime import datetime, timezone
from unittest.mock import patch

import httpx

from bench import server
from bench.analysis import summarize
from bench.files import ART, CONFIG, DATA, ROOT, file_hash, jsonl, keyed, read, rel, rows, write
from bench.replay import preload, workload
from bench.score import score
from bench.study import check_worker, counter_snapshot, metrics, telemetry
from .plan import CAMPAIGNS, PLAN, REQUESTS, archive_inventory, check_source, load_plan, normalized_argv, preservation


def clocks():
    lo = time.perf_counter_ns()
    wall = time.time_ns()
    hi = time.perf_counter_ns()
    return {"monotonic_ns": (lo + hi) // 2, "realtime_ns": wall, "read_bracket_ns": hi - lo}


def job_run(path, job, plan, dev):
    arm, profiled = job["condition"], job["profile"]
    matrix = read(CONFIG / "final_comparison.yaml")
    cfg = {**matrix["configs"][arm], "stage": "matched-profile" if profiled else "matched-companion"}
    timeout = cfg["contract"]["timeout_seconds"]
    order = plan["request_order"]
    manifest = [dev[k] for k in order]
    prepared = preload(manifest, cfg)
    warm = plan["warmup"]
    warm_inputs = preload([dev[k] for k in warm["samples"]], cfg)
    identity = plan["arms"][arm]
    write(path / "protocol.json", {**job, "stage": cfg["stage"], "sample_order": order, "concurrency": plan["concurrency"],
                                   "plan_sha256": file_hash(PLAN), "warmup": warm, "collector_sha256": plan["collector_sha256"]})
    with server.serve(cfg, path, profile=profiled) as (base, worker):
        controls = check_worker(cfg, worker)
        write(path / "controls.json", controls)
        launch = read(path / "launch.json")
        if (controls != plan["common_controls"] or launch["revision"] != identity["revision"]
                or normalized_argv(launch["argv"]) != identity["profile_argv" if profiled else "base_argv"]
                or {k: worker[k] for k in identity["worker_identity"]} != identity["worker_identity"]
                or file_hash(path / "packages.txt") != plan["packages_sha256"]):
            raise ValueError("Actual launch, worker identity, graph captures or package inventory differs from plan")
        for c in warm["concurrencies"]:
            records = asyncio.run(workload(base, warm_inputs, path / "warmup" / f"c{c}", c, timeout))
            if any(r["status"] != "completed" for r in records):
                raise RuntimeError(f"Warm-up failed at C={c}")
        metrics(base, path / "metrics-before.txt")
        write(path / "counters-before.json", counter_snapshot(path))
        times = {"after_warmup": clocks()}
        with httpx.Client(trust_env=False, timeout=180) as admin:
            if profiled:
                times["start_profile_sent"] = clocks()
                response = admin.post(base + "/start_profile")
                response.raise_for_status()
                times["start_profile_ack"] = clocks()
            start_byte = (path / "server.log").stat().st_size
            try:
                with telemetry(path):
                    times["before_replay"] = clocks()
                    records = asyncio.run(workload(base, prepared, path / "measured", plan["concurrency"], timeout))
                    times["after_replay_and_buffered_writes"] = clocks()
            finally:
                end_byte = (path / "server.log").stat().st_size
                write(path / "measured-log-window.json", {"start_byte": start_byte, "end_byte": end_byte})
                try:
                    if profiled:
                        times["stop_profile_sent"] = clocks()
                        response = admin.post(base + "/stop_profile")
                        response.raise_for_status()
                        times["stop_profile_ack"] = clocks()
                finally:
                    write(path / "boundaries.json", times)
        write(path / "counters-after.json", counter_snapshot(path))
        metrics(base, path / "metrics-after.txt")
    scored = score(manifest, records)
    jsonl(path / "scores.jsonl", scored)
    summary = summarize(records, scored)
    write(path / "summary.json", summary)
    write(path / "outcome.json", {"state": "measured"})
    print(f"{path.name}: {summary['completed']}/{summary['expected']}, {summary['makespan_s']:.3f} s", flush=True)


def collect():
    plan = load_plan()
    check_source(plan)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    def terminate(signum, frame):
        raise KeyboardInterrupt("Interrupted during matched profiling")
    signal.signal(signal.SIGTERM, terminate)
    dev = keyed(rows(DATA / "dev_manifest.jsonl"))
    if list(dev) != plan["request_order"]:
        raise ValueError("Development order differs from plan")
    for r in rows(REQUESTS):
        if file_hash(ROOT / r["request_path"]) != r["request_sha256"] or file_hash(ROOT / r["image_path"]) != r["image_sha256"]:
            raise ValueError(f"Original request or page bytes unavailable for {r['sample_id']}")
    nonce = uuid.uuid4().hex[:10]
    campaign = CAMPAIGNS / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + nonce)
    campaign.mkdir(parents=True, exist_ok=False)
    jobs = [{**j, "run": f"{i:02d}-{j['condition']}-{'on' if j['profile'] else 'off'}-{nonce}"} for i, j in enumerate(plan["jobs"], 1)]
    write(campaign / "campaign.json", {"id": campaign.name, "plan_sha256": file_hash(PLAN), "jobs": jobs})
    shutil.copyfile(PLAN, campaign / "plan.json")
    shutil.copyfile(REQUESTS, campaign / "requests.jsonl")
    print(rel(campaign), flush=True)
    print("Hashing protected archives before collection.", flush=True)
    write(campaign / "preservation-before.json", archive_inventory())
    # The original launch helper writes model-verification receipts beside its serve-help file.
    # Give this process its own setup directory so even those archived receipts stay untouched.
    runtime_root = campaign / "runtime"
    (runtime_root / "setup").mkdir(parents=True)
    shutil.copyfile(ART / "setup/serve-help.txt", runtime_root / "setup/serve-help.txt")
    try:
        with patch.object(server, "ART", runtime_root):
            for job in jobs:
                path = campaign / "runs" / job["run"]
                path.mkdir(parents=True, exist_ok=False)
                print(f"Starting {rel(path)}", flush=True)
                try:
                    job_run(path, job, plan, dev)
                except BaseException as exc:
                    write(path / "outcome.json", {"state": "interrupted" if isinstance(exc, KeyboardInterrupt) else "blocked",
                                                 "reason": str(exc), "traceback": traceback.format_exc()})
                    raise
    finally:
        preservation(campaign)
    return campaign
