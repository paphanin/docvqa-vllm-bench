"""Run one owned Q1 process at C=8 using the existing unprofiled replay and observers."""
import asyncio
import json
import os
import threading
import time
import traceback
from contextlib import contextmanager
from unittest.mock import patch

import httpx

from bench import files, server
from bench.analysis import summarize
from bench.files import DATA, ROOT, file_hash, jsonl, keyed, read, rows, write
from bench.replay import preload, workload
from bench.score import score
from bench.study import check_worker, counter_snapshot, metrics
from matched_profile.analysis import concurrency
from matched_profile.collect import clocks
from nvfp4.collect import extra, prepared_instances
from nvfp4.telemetry import INTERVAL_NS, telemetry
from prefill_graph.campaign import graph_snapshot


GAUGES = ("vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting")


@contextmanager
def sample_gauges(base, path):
    """Scrape the existing single-engine Prometheus gauges on the GPU sampler's cadence."""
    stop = threading.Event()

    def sample():
        with (path/"gauge-samples.jsonl").open("x", buffering=1) as out, httpx.Client(trust_env=False, timeout=2) as client:
            target = time.perf_counter_ns()
            sequence = 0
            while not stop.is_set():
                before = time.perf_counter_ns()
                values = {}
                error = None
                try:
                    response = client.get(base+"/metrics")
                    after = time.perf_counter_ns()
                    response.raise_for_status()
                    for line in response.text.splitlines():
                        name = line.split("{", 1)[0]
                        if name in GAUGES:
                            if name in values:
                                raise ValueError("Multiple engine series for "+name)
                            values[name] = float(line.rsplit(" ",1)[1])
                except (httpx.HTTPError, ValueError) as exc:
                    after = time.perf_counter_ns()
                    error = repr(exc)
                out.write(json.dumps({"sequence":sequence, "query_before_perf_counter_ns":before,
                    "query_after_perf_counter_ns":after, "values":values, "error":error})+"\n")
                sequence += 1
                target += INTERVAL_NS
                now = time.perf_counter_ns()
                if target <= now:
                    target += ((now-target)//INTERVAL_NS+1)*INTERVAL_NS
                stop.wait((target-now)/1e9)

    thread = threading.Thread(target=sample, name="kv-capacity-prometheus")
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def validate(path, cfg, worker, plan, arm):
    controls = check_worker(cfg,worker)
    write(path/"controls.json",controls)
    historical = plan["historical_controls"]
    for key in ("attention","runner","dtype","mm","offload"):
        assert controls[key] == historical[key], key
    for key in ("block_size","cache_dtype","kv_cache_layout","enable_extensible_kv_cache","enable_prefix_caching"):
        assert controls["cache"][key] == historical["cache"][key], key
    assert cfg["workload"]["kv_cache_memory_bytes"] == (768 if arm=="K0" else 1536)*2**20
    assert cfg["budget"] == 2048 and cfg["workload"]["max_num_seqs"] == 8
    assert worker["quantization"]=="fp8" and any("DeepGemm" in k or "DeepGEMM" in k for k in worker["linear_kernels"])
    assert file_hash(path/"packages.txt")==plan["packages_sha256"]
    launch = read(path/"launch.json")
    assert all(launch[k]==v for k,v in plan["pins"][arm].items())
    for name in ("pre-model-config.json","final-worker-config.json"):
        resolved = read(path/name)
        comp = resolved["compilation_config"]
        assert comp["compile_ranges_endpoints"]==[8192] and not comp["compile_mm_encoder"] and not comp["cudagraph_mm_encoder"]
        assert comp["cudagraph_mode"]=="CUDAGraphMode.FULL_AND_PIECEWISE"
        assert comp["prefill_cudagraph_capture_token_sizes"]==[1,2,4,8] and comp["decode_cudagraph_capture_request_sizes"]==list(range(1,9))
        assert resolved["model_config"]["max_model_len"]==1152 and resolved["scheduler_config"]["max_num_batched_tokens"]==2048
        assert resolved["scheduler_config"]["max_num_seqs"]==8 and resolved["speculative_config"] is None
    ident = read(path/"module-identity.json")
    assert not ident["encoder_graph_manager"] and len(ident["vision_do_not_compile"])==28 and all(ident["vision_do_not_compile"].values())


def run(c, plan, job):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    arm, pair = job["arm"], job["pair"]
    assert arm in ("K0","K1") and plan["concurrency"]==8
    cfg = {**plan["configs"][arm],"stage":"kv-capacity-confirmation" if pair else "kv-capacity-development","repetition":pair}
    path = c/"runs"/job["id"]
    path.mkdir(parents=True, exist_ok=False)
    try:
        spec = plan["instances"][str(pair)]
        assert file_hash(ROOT/spec["file"])==spec["sha256"]
        items = rows(ROOT/spec["file"])
        dev = keyed(rows(DATA/"dev_manifest.jsonl"))
        feed,expected = prepared_instances(items,keyed(rows(DATA/"eval_manifest.jsonl")) if pair else dev,cfg)
        warm_ids = plan["warmup"]["samples"]
        assert len(warm_ids)==8 and len(set(warm_ids))==4
        warm = [(body,{**meta,"page_id":page,"sample_id":f"warm-{i+1:02d}-{page}"})
                for i,(page,(body,meta)) in enumerate(zip(warm_ids,preload([dev[k] for k in warm_ids],cfg),strict=True))]
        timeout = cfg["contract"]["timeout_seconds"]
        write(path/"protocol.json",{**job,"instance_manifest":spec,"warmup":plan["warmup"],"concurrency":8,
              "plan_sha256":file_hash(c/"plan.json"),"primary_client_sha256":file_hash(ROOT/"bench/replay.py"),
              "telemetry_sha256":file_hash(ROOT/"nvfp4/telemetry.py"),"gauge_interval_ns":INTERVAL_NS})
        original = server.serve_args
        def argv(*args, **kwargs):
            result = original(*args,**kwargs)
            result[result.index("--worker-cls")+1] = "nvfp4.worker.NVWorker"
            return result

        with patch.object(server,"serve_args",argv), patch.object(server,"ART",c/"runtime"), patch.object(files,"ART",c/"runtime"), server.serve(cfg,path) as (base,worker):
            validate(path,cfg,worker,plan,arm)
            write(path/"compiler-startup.json",extra(path))
            warm_log = []
            for wc in (1,4,8):
                start = clocks()
                records = asyncio.run(workload(base,warm,path/"warmup"/f"c{wc}",wc,timeout))
                warm_log.append({"concurrency":wc,"start":start,"end":clocks(),"compiler":extra(path),"peak_in_flight":concurrency(records)})
                write(path/"warmup-boundaries.json",warm_log)
                assert len(records)==8 and all(r["status"]=="completed" for r in records)
            metrics(base,path/"metrics-before.txt")
            write(path/"counters-before.json",counter_snapshot(path))
            write(path/"compiler-before.json",extra(path))
            dispatch = graph_snapshot(path)
            write(path/"dispatch-warmup.json",dispatch)
            bounds = {"after_warmup":clocks()}
            begin = (path/"server.log").stat().st_size
            try:
                with telemetry(path), sample_gauges(base,path):
                    bounds["before_replay"] = clocks()
                    records = asyncio.run(workload(base,feed,path/"measured",8,timeout))
                    bounds["after_replay_and_buffered_writes"] = clocks()
            finally:
                write(path/"measured-log-window.json",{"start_byte":begin,"end_byte":(path/"server.log").stat().st_size})
                write(path/"boundaries.json",bounds)
            metrics(base,path/"metrics-after.txt")
            write(path/"compiler-after.json",extra(path))
            write(path/"counters-after.json",counter_snapshot(path))
            after = graph_snapshot(path)
            assert after["rows"][:len(dispatch["rows"])]==dispatch["rows"] and after["fields"]==dispatch["fields"]
            steps = [dict(zip(after["fields"],r,strict=True)) for r in after["rows"][len(dispatch["rows"]):]]
            jsonl(path/"dispatch.jsonl",steps)
        scores = score(expected,records)
        for s,item in zip(scores,items,strict=True):
            assert s["sample_id"]==item["instance_id"]
            s.update(page_id=item["page_id"],pass_index=item["pass"])
        jsonl(path/"scores.jsonl",scores)
        summary = summarize(records,scores)
        write(path/"summary.json",summary)
        write(path/"client-load.json",{"max_in_flight":concurrency(records),"requested_slots":8,
              "records":len(records),"method":"Sweep monotonic t_submit and t_ready or t_failure events."})
        write(path/"outcome.json",{"state":"measured"})
        print(f"{path.name}: {summary['completed']}/{summary['expected']} in {summary['makespan_s']:.4f} s",flush=True)
    except BaseException as exc:
        write(path/"outcome.json",{"state":"blocked","error":repr(exc),"traceback":traceback.format_exc()})
        raise
