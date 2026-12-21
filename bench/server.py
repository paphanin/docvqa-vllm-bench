import contextlib
import importlib.metadata as md
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from .files import ART, CONFIG, DATA, ROOT, archive_source, atomic, encode, file_hash, read, rel, write


def capture(command):
    p = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    return {"command": command, "returncode": p.returncode, "output": p.stdout.strip()}


def gpu():
    return {key: capture(["nvidia-smi", query, "--format=csv,noheader,nounits"])["output"] for key, query in (
        ("device", "--query-gpu=name,driver_version,compute_cap,display_active,memory.total,memory.used,memory.free"),
        ("compute", "--query-compute-apps=pid,process_name,used_memory"))}


def doctor():
    os.environ.pop("VLLM_USE_V2_MODEL_RUNNER",None)
    os.environ["VLLM_WSL2_ENABLE_PIN_MEMORY"]="1"
    import torch
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    versions = {key: md.version(key) for key in ("vllm", "torch", "transformers", "tokenizers", "b12x", "httpx")}
    snapshot = {"os": platform.platform(), "kernel": platform.release(), "python": sys.version, "versions": versions,
                "cuda_build": torch.version.cuda, "gpu": gpu(), "cuda_available": torch.cuda.is_available(),
                "sharing": "desktop-shared", "python_executable": sys.executable,
                "pin_memory_available": current_platform.is_pin_memory_available(),
                "wsl_pin_setting": os.environ.get("VLLM_WSL2_ENABLE_PIN_MEMORY"),
                "old_runner_selector": os.environ.get("VLLM_USE_V2_MODEL_RUNNER")}
    if snapshot["cuda_available"] and snapshot["pin_memory_available"]:
        host = torch.tensor([23],dtype=torch.int32,pin_memory=True)
        mapped = get_accelerator_view_from_cpu_tensor(host)
        snapshot["uva_probe"] = {"host_pinned":host.is_pinned(),"mapped_device":str(mapped.device),
                                 "read_via_gpu":int((mapped+1).item())}
    write(ART / "setup/environment.json", snapshot)
    return snapshot


def snapshot_path(variant):
    from huggingface_hub import snapshot_download

    source = read(ROOT / "sources.json")["models"][variant]
    names = list(source["files"])
    kwargs = dict(repo_id=source["id"], revision=source["revision"], allow_patterns=names, token=False)
    try:
        path = Path(snapshot_download(**kwargs, local_files_only=True))
        if not all((path / name).is_file() for name in names):
            raise FileNotFoundError("partial snapshot")
    except (OSError, FileNotFoundError):
        path = Path(snapshot_download(**kwargs))
    if path.name != source["revision"]:
        raise ValueError("checkpoint path lacks the pinned revision")
    verification = {}
    for name, meta in source["files"].items():
        actual = file_hash(path / name)
        if actual != meta.get("expected_sha256", meta.get("sha256")):
            raise ValueError(f"wrong bytes for {variant}/{name}")
        verification[name] = actual
    write(ART / "setup" / f"{variant}-verified-snapshot.json", {"path": str(path), "sha256": verification})
    return path


def serve_args(cfg, model, port, profile_dir=None):
    work, runtime, contract = cfg["workload"], cfg["runtime"], cfg["contract"]
    args = [str(Path(sys.executable).with_name("vllm")), "serve", str(model),
            "--host", "127.0.0.1", "--port", str(port), "--served-model-name", contract["alias"],
            "--dtype", runtime["dtype"], "--kv-cache-dtype", runtime["kv_cache_dtype"],
            "--kv-cache-memory-bytes", str(work["kv_cache_memory_bytes"]), "--disable-extensible-kv-cache",
            "--block-size", str(work["block_size"]), "--max-model-len", str(work["max_model_len"]),
            "--max-num-seqs", str(work["max_num_seqs"]), "--cpu-offload-gb", "0",
            "--async-scheduling", "--enable-chunked-prefill", "--stream-interval", "1",
            "--disable-prefix-caching", "--mm-processor-cache-gb", "0", "--mm-processor-device", "cpu", "--limit-mm-per-prompt", '{"image":1,"video":0}',
            "--mm-processor-kwargs", encode(contract["mm_processor_kwargs"]).decode(),
            "--attention-backend", runtime["attention_backend"], "--compilation-config", encode(cfg["compile"]).decode(),
            "--generation-config", "vllm", "--seed", str(contract["generation"]["seed"]), "--worker-cls", "bench.worker.EvidenceWorker"]
    if cfg["budget"] is not None:
        args += ["--max-num-batched-tokens", str(cfg["budget"])]
    if profile_dir:
        args += ["--enable-per-request-metrics","--enable-prompt-tokens-details","--cudagraph-metrics",
                 "--profiler-config", encode({"profiler":"torch","torch_profiler_dir":str(profile_dir),
                    "torch_profiler_with_stack":False}).decode()]
    return args


def assert_owned(proc, port):
    import psutil

    if proc.poll() is not None:
        raise RuntimeError(f"owned server exited {proc.returncode}")
    root = psutil.Process(proc.pid)
    for member in [root, *root.children(recursive=True)]:
        try:
            if os.getpgid(member.pid) == proc.pid and any(
                conn.status == "LISTEN" and conn.laddr.ip == "127.0.0.1" and conn.laddr.port == port
                for conn in member.net_connections(kind="tcp")
            ):
                return member.pid
        except (psutil.NoSuchProcess, ProcessLookupError):
            continue
    raise RuntimeError("loopback listener does not belong to the launched process group")


def stop_owned(proc, path):
    import psutil

    def ours():
        if proc.poll() is None and os.getpgid(proc.pid) == proc.pid:
            return True
        # Handle an early-dead API process with surviving engine children.
        for p in psutil.process_iter(["pid"]):
            try:
                if os.getpgid(p.pid) == proc.pid and p.environ().get("DOCVQA_RUN_DIR") == str(path):
                    return True
            except (ProcessLookupError, psutil.Error):
                continue
        return False
    if ours():
        os.killpg(proc.pid, signal.SIGTERM)
        deadline = time.monotonic() + 30
        while ours() and time.monotonic() < deadline:
            time.sleep(.25)
        if ours():
            os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=15)
    write(path / "cleanup.json", {"owned_process_group": proc.pid, "exit_code": proc.returncode})


@contextlib.contextmanager
def serve(cfg, path, profile=False):
    variant = cfg["variant"]
    runtime = cfg["runtime"]
    version = md.version("vllm")
    if version != runtime["vllm"]:
        raise RuntimeError(f"requires vllm=={runtime['vllm']}, found {version}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")}
    env.update(VLLM_WSL2_ENABLE_PIN_MEMORY="1", VLLM_NO_USAGE_STATS="1", CUDA_VISIBLE_DEVICES="0",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", DOCVQA_RUN_DIR=str(path),
               DOCVQA_COUNTER_SOCKET="docvqa-" + path.name, DOCVQA_GRIDS="1" if profile or cfg["stage"] == "smoke" else "0",
               DOCVQA_PROFILE="1" if profile else "0",
               DOCVQA_COMPILE_RANGES=encode(runtime["decoder_compile_range_endpoints"]).decode(),
               PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    setup = ART / "setup"
    packages = capture([sys.executable, "-m", "pip", "freeze", "--all"])
    if packages["returncode"]:
        raise RuntimeError("could not freeze environment")
    atomic(path / "packages.txt", (packages["output"] + "\n").encode())
    machine = gpu()
    write(path / "environment.json", {"gpu_before": machine, "sharing": "desktop-shared", "kernel": platform.release(),
          "python": sys.version, "vllm": version, "code": archive_source(), "wsl_pin_memory": 1,
          "removed_runner_selector": "unset", "wheel_lock_sha256": file_hash(CONFIG / "wheels.json")})
    source = read(ROOT / "sources.json")["models"][variant]
    checkpoint = Path.home() / ".cache/huggingface/hub" / ("models--" + source["id"].replace("/", "--")) / "snapshots" / source["revision"]
    profile_path = path / "traces" if profile else None
    cmd = serve_args(cfg, checkpoint, port, profile_path)
    write(path / "launch.json", {"argv": cmd, "revision": source["revision"], "id": source["id"], "config": cfg})
    # This is a lower-bound check. It never evicts another user's GPU job.
    weights = sum(v["size"] for k,v in source["files"].items() if k.endswith(".safetensors"))
    if variant == "B0":
        weights = read(DATA / "raw/models/B0/model.safetensors.index.json")["metadata"]["total_size"]
    free = int(machine["device"].splitlines()[0].split(",")[-1]) * (1 << 20)
    admission = {"free_bytes": free, "resident_checkpoint_bytes": weights,
                 "fixed_kv_bytes": cfg["workload"]["kv_cache_memory_bytes"], "gpu": machine}
    write(path / "admission.json", admission)
    if free < weights + admission["fixed_kv_bytes"]:
        raise RuntimeError(f"GPU admission blocked before launch: {free:,} bytes free, resident checkpoint {weights:,} plus fixed KV {admission['fixed_kv_bytes']:,} bytes")
    checkpoint = snapshot_path(variant)
    cmd = serve_args(cfg, checkpoint, port, profile_path)
    write(path / "launch.json", {"argv": cmd, "revision": source["revision"], "id": source["id"], "config": cfg})
    for arg in cmd:
        if arg.startswith("--") and arg not in (setup / "serve-help.txt").read_text():
            raise ValueError(f"option missing from installed vllm help: {arg}")
    start = time.perf_counter_ns()
    with (path / "server.log").open("xb") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            with httpx.Client(trust_env=False, timeout=3) as client:
                deadline = time.monotonic() + 1200
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(f"server exited {proc.returncode}; see {rel(path)}/server.log")
                    try:
                        # Verify the socket owner before sending any model requests.
                        if client.get(base + "/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(.5)
                else:
                    raise TimeoutError("server startup exceeded 1200 s")
                listener = assert_owned(proc, port)
                response = client.get(base + "/v1/models")
                response.raise_for_status()
                models = response.json()
                write(path / "models.json", models)
                if [(m["id"], m["root"]) for m in models["data"]] != [(cfg["contract"]["alias"], str(checkpoint))]:
                    raise RuntimeError("served alias/checkpoint identity mismatch")
                effective = read(path / "worker.json")
                if effective["runner"] != runtime["runner"] or effective["checkpoint"] != str(checkpoint):
                    raise RuntimeError("worker runner/checkpoint mismatch")
                write(path / "startup.json", {"duration_ns": time.perf_counter_ns()-start, "launcher_pid": proc.pid,
                      "listener_pid": listener, "process_group": proc.pid, "gpu_after_start": gpu()})
            yield base, effective
        finally:
            try:
                write(path/"gpu-before-shutdown.json",gpu())
            finally:
                stop_owned(proc, path)
