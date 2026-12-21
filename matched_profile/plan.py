"""Freeze the archived launch contracts, existing request bytes and acquisition code."""
import dataclasses
import importlib.metadata as metadata
import platform
import sys
from pathlib import Path

from bench.files import ART, CONFIG, DATA, ROOT, atomic, digest, encode, file_hash, jsonl, keyed, read, rel, rows, source_state, write
from bench.server import capture, gpu, serve_args

HERE = Path(__file__).resolve().parent
PLAN = HERE / "plan.json"
REQUESTS = HERE / "requests.jsonl"
SEAL = HERE / "plan.sha256"
CAMPAIGNS = ART / "matched"
ARCHIVED = {"B0": "20261123T131231Z-confirm-B0-a1d48219", "Q1": "20261123T131515Z-confirm-Q1-dbb5d9a9"}
JOBS = [("B0", True), ("Q1", True), ("Q1", False), ("B0", False)]


def collection_hashes():
    return {name: file_hash(HERE / name) for name in ("__init__.py", "collect.py", "plan.py")}


def normalized_argv(args):
    args = list(args)
    args[args.index("--port") + 1] = "<private-loopback-port>"
    if "--profiler-config" in args:
        import json
        pos = args.index("--profiler-config") + 1
        options = json.loads(args[pos])
        options["torch_profiler_dir"] = "<run>/traces"
        args[pos] = encode(options).decode()
    return args


def profiler_contract():
    from vllm.config import ProfilerConfig
    from vllm.profiler.wrapper import get_default_torch_profiler_activities

    opts = ProfilerConfig(profiler="torch", torch_profiler_dir="/diagnostic-traces", torch_profiler_with_stack=False)
    resolved = dataclasses.asdict(opts)
    resolved["torch_profiler_dir"] = "<run>/traces"
    return {"resolved": resolved, "worker_activities": [a.name for a in get_default_torch_profiler_activities()],
            "frontend_activities": ["CPU"], "scope": "Rank zero worker CPU and CUDA, AsyncLLM frontend CPU",
            "worker_hooks": "Archived EvidenceWorker encoder record_function, stream CUDA events and observed grids in profiled jobs only",
            "boundaries": "After warm-up and counter snapshots, await /start_profile, submit all 20, await last terminal and buffered persistence, then /stop_profile and flush. No warm-up, delay, step limit or scheduled discard inside the profile.",
            "clocks": "Client perf_counter_ns. Bracket time_ns readings with perf_counter_ns at each control boundary. Kineto Chrome ts and dur in microseconds, absolute epoch = baseTimeNanoseconds + ts * 1000."}


def load_plan():
    plan = read(PLAN)
    if file_hash(PLAN) != SEAL.read_text().strip() or file_hash(REQUESTS) != plan["request_manifest_sha256"]:
        raise ValueError("Diagnostic plan or selected requests changed after freezing")
    return plan


def check_source(plan):
    matrix_path = CONFIG / "final_comparison.yaml"
    if (file_hash(matrix_path) != plan["matrix_sha256"] or source_state()["sha256"] != plan["benchmark_source_sha256"]
            or collection_hashes() != plan["collector_sha256"] or file_hash(CONFIG / "wheels.json") != plan["wheel_lock_sha256"]):
        raise ValueError("Collection code, runtime lock or archived matrix differs from plan")
    for name, expected in plan["input_files"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Frozen input changed: {name}")


def freeze():
    if SEAL.exists():
        plan = load_plan()
        check_source(plan)
        print(f"Verified existing plan {file_hash(PLAN)}")
        return
    matrix_path = CONFIG / "final_comparison.yaml"
    matrix = read(matrix_path)
    if file_hash(matrix_path) != (CONFIG / "final_comparison.sha256").read_text().strip() or source_state() != matrix["code"]:
        raise ValueError("Checkout differs from the archived code or matrix")
    env = read(ART / "setup/environment.json")
    versions = {k: metadata.version(k) for k in env["versions"]}
    packages = capture([sys.executable, "-m", "pip", "freeze", "--all"])
    if versions != env["versions"] or packages["returncode"] or digest((packages["output"] + "\n").encode()) != matrix["packages"]:
        raise ValueError("Installed environment differs from the frozen package inventory")
    dev = rows(DATA / "dev_manifest.jsonl")
    inputs = keyed(rows(DATA / "input_metadata.jsonl"))
    selected = []
    for item in dev:
        record = inputs[item["sample_id"]]
        sha = record["request_sha256"]
        body = ART / "bodies" / f"{sha}.json"
        if (file_hash(body) != sha or file_hash(ROOT / item["image_path"]) != item["image_sha256"]
                or record["B0"] != record["Q1"] or record["image_sha256"] != item["image_sha256"]):
            raise ValueError(f"Existing image, processor or canonical body differs for {item['sample_id']}")
        selected.append({k: item[k] for k in ("sample_id", "question_sha256", "image_sha256", "image_path", "width", "height")})
        selected[-1].update(request_sha256=sha, request_path=rel(body), processor=record["B0"])
    if len(keyed(selected)) != 20 or matrix["client_concurrency"] != 4:
        raise ValueError("Expected the original 20-page development manifest at C=4")
    jsonl(REQUESTS, selected)
    arms = {}
    for name, archived in ARCHIVED.items():
        path = ART / "runs" / archived
        launch, worker = read(path / "launch.json"), read(path / "worker.json")
        cfg = matrix["configs"][name]
        if (launch["config"] != {**cfg, "repetition": 1} or read(path / "controls.json") != matrix["controls"]
                or cfg["budget"] != 2048 or worker["cache"]["kv_cache_memory_bytes"] != 768 << 20):
            raise ValueError(f"Archived {name} disagrees with the final matrix")
        for expected in read(ART / "setup" / f"{name}-verified-snapshot.json")["sha256"]:
            if not (Path(worker["checkpoint"]) / expected).is_file():
                raise FileNotFoundError(f"Missing cached {name} checkpoint file {expected}")
        base = normalized_argv(serve_args(cfg, worker["checkpoint"], 1))
        if base != normalized_argv(launch["argv"]):
            raise ValueError(f"Generated {name} launch differs from archive")
        arms[name] = {"model": launch["id"], "revision": launch["revision"], "checkpoint": worker["checkpoint"],
                      "archive": rel(path), "launch_sha256": file_hash(path / "launch.json"),
                      "worker_sha256": file_hash(path / "worker.json"), "base_argv": base,
                      "profile_argv": normalized_argv(serve_args(cfg, worker["checkpoint"], 1, Path("/diagnostic-traces"))),
                      "worker_identity": {k: worker[k] for k in ("runner", "version", "quantization", "linear_methods", "linear_kernels",
                                          "parameter_bytes_by_device", "scheduler_effective_limits", "cache", "mm", "attention_backends", "compile", "offload")}}
    plan = {"matrix_sha256": file_hash(matrix_path), "benchmark_source_sha256": matrix["code"]["sha256"],
            "collector_sha256": collection_hashes(), "wheel_lock_sha256": matrix["build"], "packages_sha256": matrix["packages"],
            "versions": versions, "python": sys.version, "python_executable": sys.executable, "kernel": platform.release(),
            "gpu_at_freeze": gpu(), "platform": env["os"], "cuda_build": env["cuda_build"],
            "request_manifest": rel(REQUESTS), "request_manifest_sha256": file_hash(REQUESTS),
            "input_files": {rel(p): file_hash(p) for p in (DATA / "dev_manifest.jsonl", DATA / "input_metadata.jsonl", CONFIG / "request.json",
                                      CONFIG / "workload.json", ROOT / "sources.json", CONFIG / "model_identity.json")},
            "concurrency": 4, "request_order": [x["sample_id"] for x in selected], "warmup": matrix["warmup"],
            "request_contract": matrix["configs"]["B0"]["contract"], "common_controls": matrix["controls"],
            "arms": arms, "profile": profiler_contract(),
            "jobs": [{"condition": arm, "profile": enabled} for arm, enabled in JOBS],
            "output": "artifacts/matched/<UTC>-<nonce>/runs/<ordinal>-<condition>-<on|off>-<nonce>",
            "additional_collection": "No further runs planned. Reconsider only if the specified C=4 attribution or coverage fails."}
    write(PLAN, plan)
    atomic(SEAL, (file_hash(PLAN) + "\n").encode())
    print(f"Frozen {len(selected)} development requests and four jobs. Plan {file_hash(PLAN)}", flush=True)


def archive_inventory():
    groups = {name: [p for p in (ART / name).rglob("*") if p.is_file()]
              for name in ("runs", "bodies", "analysis", "figures", "study", "source")}
    groups["frozen_inputs"] = [p for p in DATA.iterdir() if p.is_file()] + list((DATA / "images").glob("*"))
    groups["controls"] = [p for p in CONFIG.rglob("*") if p.is_file()] + [ROOT / "sources.json"]
    groups["published"] = [ROOT / n for n in ("BENCHMARK_REPORT.md", "SCORING.md", "SMOKE_REPORT.md", "EXPERIMENT_PLAN.md")]
    inventory = {k: {rel(p): file_hash(p) for p in sorted(paths)} for k, paths in groups.items()}
    return inventory


def preservation(campaign):
    before, after = read(campaign / "preservation-before.json"), archive_inventory()
    changes = {}
    summary = {}
    for group, old in before.items():
        new = after[group]
        changes[group] = [p for p in sorted(old.keys() | new.keys()) if old.get(p) != new.get(p)]
        summary[group] = {"files_before": len(old), "files_after": len(new), "sha256_before": digest(encode(old)),
                          "sha256_after": digest(encode(new)), "changed_paths": changes[group]}
    passed = not any(changes.values())
    write(campaign / "preservation.json", {"passed": passed, "groups": summary})
    if not passed:
        raise ValueError("Protected archive changed; see preservation.json")
