import asyncio
import contextlib
import copy
import json
import os
import random
import socket
import subprocess
import traceback
from pathlib import Path

import httpx

from .data import verify
from .files import ART, CONFIG, DATA, ROOT, atomic, digest, encode, file_hash, jsonl, keyed, read, rel, reproduction_source, rows, run_dir, source_state, write
from .replay import preload, workload
from .score import score
from .server import gpu, serve


def config(stage, condition="B0", rep=0, budget=None):
    runtime = read(CONFIG / "runtime.json")
    study = read(CONFIG / "workload.json")
    if verify()["manifest_sha256"] != study["manifest_sha256"] or file_hash(DATA / "input_metadata.jsonl") != study["inputs_sha256"] or file_hash(CONFIG / "request.json") != study["contract_sha256"]:
        raise ValueError("frozen workload or request contract changed")
    comp = dict(runtime["compilation"])
    if condition == "G1":
        comp.update(cudagraph_mm_encoder=True, encoder_cudagraph_token_budgets=[256, 512, 768, 1024],
                    encoder_cudagraph_max_vision_items_per_batch=1)
    if condition == "Q1" and not study["q1_inputs_equal"]:
        raise ValueError("FP8 offline processed inputs differ")
    return {"stage": stage, "condition": condition, "variant": "Q1" if condition == "Q1" else "B0",
            "budget": budget, "repetition": rep, "workload": study, "runtime": runtime,
            "compile": comp, "contract": read(CONFIG / "request.json")}


def check_worker(cfg, actual):
    c, s, comp = actual["cache"], actual["scheduler"], actual["compile"]
    work = cfg["workload"]
    expected = {"runner": (actual["runner"], cfg["runtime"]["runner"]),
                "dtype": (actual["dtype"], "torch.bfloat16"),
                "resident": (all(k.startswith("cuda") for k in actual["parameter_bytes_by_device"]), True),
                "kv bytes": (c["kv_cache_memory_bytes"], work["kv_cache_memory_bytes"]),
                "kv dtype": (c["cache_dtype"], "bfloat16"), "block size": (c["block_size"], work["block_size"]),
                "extensible": (c["enable_extensible_kv_cache"], False), "prefix cache": (c["enable_prefix_caching"], False),
                "mm cache": (actual["mm"]["mm_processor_cache_gb"], 0), "mm kwargs": (actual["mm"]["mm_processor_kwargs"], {**cfg["contract"]["mm_processor_kwargs"],"device":"cpu"}),
                "async": (s["async_scheduling"], True), "chunked": (s["enable_chunked_prefill"], True),
                "stream": (s["stream_interval"], 1), "sequences": (s["max_num_seqs"], work["max_num_seqs"]),
                "pin_memory": (actual["pin_memory_enabled"], True),
                "decoder compile ranges": (comp["compile_ranges_endpoints"],cfg["runtime"]["decoder_compile_range_endpoints"]),
                "encoder graphs": (comp["cudagraph_mm_encoder"], cfg["condition"] == "G1"),
                "kv admission": (c["num_gpu_blocks"] * c["block_size"] >= work["max_model_len"], True)}
    if cfg["budget"]:
        expected["token budget"] = (s["max_num_batched_tokens"], cfg["budget"])
    if cfg["variant"] == "Q1":
        expected["quantization"] = (actual["quantization"], "fp8")
        expected["FP8 linear backend"] = (any(k.startswith("language/") for k in actual["linear_kernels"]), True)
    for name, (found, required) in expected.items():
        if found != required:
            raise ValueError(f"resolved {name}: {found!r}, required {required!r}")
    if s["max_num_scheduled_tokens"] not in (None, s["max_num_batched_tokens"]) or s["max_num_active_seqs"] not in (None,s["max_num_seqs"]):
        raise ValueError("unexpected secondary scheduler override")
    return {"attention": actual["attention_backends"], "runner": actual["runner"], "dtype": actual["dtype"],
            "cache": c, "mm": actual["mm"], "offload": actual["offload"], "compile": {k:v for k,v in comp.items()
                if k not in ("encoder_cudagraph_token_budgets","encoder_cudagraph_max_vision_items_per_batch","cudagraph_mm_encoder")},
            "scheduler": {k:v for k,v in s.items() if k not in ("max_num_scheduled_tokens","max_num_batched_tokens")}}


def counter_snapshot(path):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(10)
        sock.connect("\0docvqa-" + path.name)
        with sock.makefile("rb") as stream:
            return json.load(stream)


@contextlib.contextmanager
def telemetry(path):
    with (path / "gpu.csv").open("x") as f:
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.free,utilization.gpu,power.draw",
                              "--format=csv,nounits", "-lms", "250"], stdout=f, stderr=subprocess.STDOUT)
        try:
            yield
        finally:
            p.terminate()
            p.wait(timeout=10)


def metrics(base, path):
    with httpx.Client(trust_env=False, timeout=10) as client:
        response = client.get(base + "/metrics")
        response.raise_for_status()
        atomic(path, response.content)


def run(cfg, manifest, concurrency, *, common=None, campaign=None):
    from .analysis import summarize
    stage, condition = cfg["stage"], cfg["condition"]
    path = run_dir(f"{stage}-{condition}")
    print(f"{rel(path)} · {len(manifest)} examples · C={concurrency}", flush=True)
    write(path / "protocol.json", {"stage":stage, "condition":condition,"repetition":cfg["repetition"],
          "concurrency":concurrency,"campaign":campaign,"sample_order":[x["sample_id"] for x in manifest],
          "manifest_hash":cfg["workload"]["manifest_sha256"],"request_contract":cfg["workload"]["contract_sha256"]})
    timeout = cfg["contract"]["timeout_seconds"]
    try:
        prepared = preload(manifest,cfg)
        warm_ids = cfg["workload"]["warmup"]
        dev = keyed(rows(DATA / "dev_manifest.jsonl"))
        warm = preload([dev[k] for k in warm_ids], cfg) if stage != "smoke" else []
        with serve(cfg, path, profile=stage=="profile") as (base, effective):
            controls = check_worker(cfg, effective)
            write(path / "controls.json", controls)
            if stage=="confirm":
                expected_packages = read(CONFIG/"final_comparison.yaml")["packages"]
                if file_hash(path/"packages.txt") != expected_packages:
                    raise ValueError("installed packages differ from the frozen development environment")
            if common is not None and controls != common:
                raise RuntimeError("resolved comparison controls differ; inspect controls.json")
            if warm:
                for warm_c in (1,2,4):
                    warm_records = asyncio.run(workload(base,warm,path/"warmup"/f"c{warm_c}",warm_c,timeout))
                    if any(r["status"] != "completed" for r in warm_records):
                        raise RuntimeError("warm-up did not complete")
            metrics(base, path / "metrics-before.txt")
            before = counter_snapshot(path)
            write(path / "counters-before.json", before)
            with httpx.Client(trust_env=False,timeout=180) as admin:
                if stage=="profile":
                    admin.post(base+"/start_profile").raise_for_status()
                log_begin = (path/"server.log").stat().st_size
                try:
                    with telemetry(path):
                        records = asyncio.run(workload(base, prepared, path/"measured", concurrency, timeout))
                finally:
                    log_end = (path/"server.log").stat().st_size
                    write(path/"measured-log-window.json",{"start_byte":log_begin,"end_byte":log_end,
                          "scope":"Encloses client workload and buffered persistence. Inspect for engine JIT or recompilation events."})
                    if stage=="profile":
                        admin.post(base+"/stop_profile").raise_for_status()
            after = counter_snapshot(path)
            write(path / "counters-after.json", after)
            metrics(base, path / "metrics-after.txt")
            if condition == "G1" and after.get("graph_hits",0) <= before.get("graph_hits",0):
                raise RuntimeError("no measured encoder graph replay verified")
        scores = score(manifest, records)
        jsonl(path / "scores.jsonl", scores)
        summary = summarize(records, scores)
        mismatches = [r["sample_id"] for r in records if r["prompt_tokens"] is not None and r["prompt_tokens"] != r["offline_prompt_tokens"]]
        if mismatches:
            raise RuntimeError(f"server/offline prompt lengths differ on {mismatches[:4]}")
        write(path / "summary.json", summary)
        write(path / "outcome.json", {"state":"measured"})
        print(json.dumps(summary),flush=True)
        return path, summary
    except BaseException as e:
        partial = path/"measured/requests.jsonl"
        if partial.exists():
            records = rows(partial)
            scored = score(manifest,records)
            jsonl(path/"partial-scores.jsonl",scored)
            write(path/"partial-summary.json",summarize(records,scored))
        write(path / "outcome.json", {"state":"interrupted" if isinstance(e,KeyboardInterrupt) else "blocked",
              "reason":str(e),"type":type(e).__name__,"traceback":traceback.format_exc()})
        raise


def smoke(n, dev):
    path, summary = run(config("smoke"), dev[:n], 1)
    write(ART / "study" / f"smoke-{n}.json", {"run":rel(path), "completed":summary["completed"]})
    from .report_parts import smoke_report
    smoke_report()
    if n == 1 and summary["completed"] != 1:
        raise RuntimeError("single request failed; inspect its wire response")


def characterize(dev):
    runs, viable, blocked = {}, [], {}
    for c in (1,2,4):
        try:
            p, s = run(config("load"),dev,c)
        except (RuntimeError,ValueError,OSError) as e:
            blocked[str(c)] = str(e)
            continue
        runs[str(c)] = rel(p)
        if s["completed"] == len(dev):
            viable.append(c)
    if not viable:
        raise RuntimeError("no feasible client concurrency")
    c = max(viable)
    selected = ROOT / runs[str(c)]
    by_id = keyed(dev)
    subset = [by_id[k] for k in read(CONFIG/"workload.json")["profile"]]
    p, _ = run(config("profile"),subset,1)
    write(ART / "study/load.json", {"runs":runs,"C":c,"baseline":rel(selected),"profile":rel(p),"blocked":blocked})


def gate(base, other, policy):
    return (other["outcome_anls"] >= base["outcome_anls"] - policy["max_anls_loss"] - 1e-12
            and other["outcome_em"] >= base["outcome_em"]-policy["max_em_loss"] - 1e-12
            and other["failures"] <= base["failures"] and other["truncations"] <= base["truncations"])


def tune(dev):
    if (CONFIG/"final_comparison.yaml").exists():
        raise RuntimeError("development selection is frozen; use reproduce for a fresh campaign")
    load = read(ART / "study/load.json")
    b = ROOT / load["baseline"]
    base, effective = read(b/"summary.json"),read(b/"worker.json")
    common = read(b/"controls.json")
    runtime = read(CONFIG/"runtime.json")
    baseline_budget = effective["scheduler"]["max_num_batched_tokens"]
    candidates = [v for v in runtime["scheduler_candidates"] if v != baseline_budget][:2]
    results, blockers = [], []
    write(CONFIG/"development_candidates.json",{"baseline":baseline_budget,"alternatives":candidates,"C":load["C"],
          "default_resolution":rel(b/"worker.json"),"common_controls":common,
          "variant_order":["official Q1, baseline scheduler","G1 if Q1 cannot run comparably"]})
    for budget in candidates:
        try:
            p,s = run(config("scheduler","S1",budget=budget),dev,load["C"],common=common)
            results.append({"budget":budget,"run":rel(p),"summary":s,"passes":gate(base,s,runtime["guardrail"])})
        except (RuntimeError,ValueError) as e:
            blockers.append({"condition":"S1","budget":budget,"error":str(e)})
    if not results:
        write(ART / "study/tuning-blockers.json",blockers)
        raise RuntimeError("no feasible non-baseline scheduler run")
    selected = max(results, key=lambda r:(r["passes"],r["summary"]["completed_per_s"],-r["summary"]["p95_ready_s"]))
    configs = {"B0":config("confirm","B0",budget=baseline_budget),"S1":config("confirm","S1",budget=selected["budget"])}
    second = None
    for candidate in ("Q1","G1"):
        try:
            cfg = config("variant",candidate,budget=baseline_budget)
            p,s = run(cfg,dev,load["C"],common=common)
            second = {"condition":candidate,"run":rel(p),"passes":gate(base,s,runtime["guardrail"])}
            configs[candidate] = config("confirm",candidate,budget=baseline_budget)
            break
        except (RuntimeError,ValueError,OSError) as e:
            blockers.append({"condition":candidate,"error":str(e)})
    evaluation = rows(DATA/"eval_manifest.jsonl")
    orders = []
    keys = list(configs)
    for i,seed in enumerate(runtime["order_seeds"]):
        order = [r["sample_id"] for r in evaluation]
        random.Random(seed).shuffle(order)
        offset = (-i) % len(keys)
        orders.append({"repetition":i+1,"seed":seed,"conditions":keys[offset:]+keys[:offset],"samples":order})
    matrix = {"configs":configs,"orders":orders,"client_concurrency":load["C"],"controls":common,
              "guardrail":runtime["guardrail"],"scheduler_development":results,"selected":selected["budget"],
              "second":second,"blockers":blockers,"baseline_dev_run":rel(b),"code":source_state(),
              "build":file_hash(CONFIG/"wheels.json"),"packages":file_hash(b/"packages.txt"),
              "warmup":{"samples":configs["B0"]["workload"]["warmup"],"concurrencies":[1,2,4],"passes_per_concurrency":1}}
    final = CONFIG/"final_comparison.yaml"
    if final.exists():
        raise RuntimeError("a frozen matrix already exists; use reproduce")
    write(final,matrix)  # JSON is a strict subset of YAML 1.2.
    (CONFIG/"final_comparison.sha256").write_text(file_hash(final)+"\n")
    diff = {"B0":{"checkpoint":read(ROOT/"sources.json")["models"]["B0"]["revision"],"token_budget":baseline_budget,"development_run":rel(b)},
            "S1":{"max_num_batched_tokens":[baseline_budget,selected["budget"]],
                  "dependent_scheduled_tokens":[baseline_budget,selected["budget"]],
                  "native_encoder_buffer_and_input_token_limits_follow_budget":True,"development_run":selected["run"]}}
    if second:
        name = second["condition"]
        diff[name] = ({"checkpoint_revision":[read(ROOT/"sources.json")["models"][k]["revision"] for k in ("B0","Q1")],
                       "resolved_quantization":[None,"fp8"],"development_run":second["run"]}
                      if name=="Q1" else {"cudagraph_mm_encoder":[False,True],"encoder_budgets":configs[name]["compile"]["encoder_cudagraph_token_budgets"],
                       "development_run":second["run"]})
    write(CONFIG/"condition_diffs.json",diff)
    from .analysis import paired_scores
    for item in results+([second] if second else []):
        p = ROOT/item["run"]
        changes, _ = paired_scores([rows(b/"scores.jsonl")],[rows(p/"scores.jsonl")])
        jsonl(ART/"analysis"/f"development-changes-{p.name}.jsonl",changes)
    write(ART/"study/tune.json",{"selected":selected,"second":second,"blockers":blockers})


def confirm(*, reproduce=False):
    matrix_file = CONFIG/"final_comparison.yaml"
    matrix = read(matrix_file)
    if file_hash(matrix_file) != (CONFIG/"final_comparison.sha256").read_text().strip():
        raise ValueError("frozen matrix changed")
    if reproduce:
        reproduction_source(matrix_file)
    elif source_state() != matrix["code"]:
        raise ValueError("Source differs from original confirmation. Use reproduce for the published checkout.")
    if file_hash(CONFIG/"wheels.json") != matrix["build"]:
        raise ValueError("benchmark source/build differs from frozen comparison")
    workload = matrix["configs"]["B0"]["workload"]
    if (verify()["manifest_sha256"] != workload["manifest_sha256"]
            or file_hash(DATA/"input_metadata.jsonl") != workload["inputs_sha256"]):
        raise ValueError("Frozen workload changed")
    import uuid
    campaign = uuid.uuid4().hex
    evaluation = keyed(rows(DATA/"eval_manifest.jsonl"))
    for rep in matrix["orders"]:
        if set(rep["samples"]) != evaluation.keys() or len(rep["samples"]) != len(evaluation):
            raise ValueError("invalid frozen sample order")
        for name in rep["conditions"]:
            cfg = copy.deepcopy(matrix["configs"][name])
            cfg["repetition"] = rep["repetition"]
            run(cfg,[evaluation[k] for k in rep["samples"]],matrix["client_concurrency"],
                common=matrix["controls"],campaign=campaign)


def execute(args):
    os.environ.pop("VLLM_USE_V2_MODEL_RUNNER",None)
    os.environ["VLLM_WSL2_ENABLE_PIN_MEMORY"]="1"
    dev = rows(DATA/"dev_manifest.jsonl")
    if args.cmd=="smoke":
        smoke(args.count,dev)
    elif args.cmd=="profile":
        characterize(dev)
    elif args.cmd=="tune":
        tune(dev)
    else:
        confirm(reproduce=args.cmd == "reproduce")
