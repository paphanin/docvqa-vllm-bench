"""Observe the actual worker after standard initialization, outside request timing."""
import os
import json
import socket
import threading
from collections import Counter
from pathlib import Path

import torch
import vllm
from vllm.v1.worker.gpu_worker import Worker

from .files import encode, write


def classname(obj):
    cls = obj if isinstance(obj, type) else type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def fields(obj, names):
    return {key: getattr(obj, key, None) for key in names.split()}


class EvidenceWorker(Worker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # v0.34.0 unconditionally appends the scheduler ceiling during config
        # resolution. Set the supported compilation field before device/model
        # initialization so Inductor sees the same dynamic range in every arm.
        comp = self.vllm_config.compilation_config
        self.native_compile_ranges = list(comp.compile_ranges_endpoints or [])
        endpoints = json.loads(os.environ["DOCVQA_COMPILE_RANGES"])
        if self.vllm_config.scheduler_config.max_num_batched_tokens > max(endpoints):
            raise ValueError("scheduler ceiling exceeds common compiled shape domain")
        comp.compile_ranges_endpoints = endpoints

    def compile_or_warm_up_model(self):
        timing = super().compile_or_warm_up_model()
        runner = self.model_runner
        cfg = self.vllm_config
        model = runner.get_model()
        methods, kernels, locations = Counter(), Counter(), Counter()
        for name, module in model.named_modules():
            method = getattr(module, "quant_method", None)
            if method is not None:
                component = "vision" if "visual" in name else ("head" if "lm_head" in name else "language")
                methods[f"{component}/{classname(method)}"] += 1
                for field in ("fp8_linear", "kernel", "linear_kernel", "block_fp8_linear"):
                    kernel = getattr(method, field, None)
                    if kernel is not None:
                        kernels[f"{component}/{classname(kernel)}"] += 1
        for parameter in model.parameters():
            locations[str(parameter.device)] += parameter.numel() * parameter.element_size()
        comp = fields(cfg.compilation_config, "prefill_cudagraph_capture_token_sizes decode_cudagraph_capture_request_sizes cudagraph_mm_encoder encoder_cudagraph_token_budgets encoder_cudagraph_max_vision_items_per_batch compile_sizes compile_ranges_endpoints")
        comp["cudagraph_mode"] = str(cfg.compilation_config.cudagraph_mode)
        comp["mode"] = str(cfg.compilation_config.mode)
        graphs = runner.cudagraph_manager
        comp["captured_token_counts"] = sorted(graphs.captured_token_counts()) if graphs else []
        comp["capture_descriptors"] = {str(mode):sorted(str(d) for d in descs)
                                       for mode,descs in getattr(graphs,"_capture_descs",{}).items()}
        offload = cfg.offload_config
        encoder = runner.model_state.encoder_runner
        manager = encoder.cudagraph_manager
        grids = []
        durations = []
        if os.environ.get("DOCVQA_PROFILE") == "1":
            execute = encoder.execute_mm_encoder
            def observe_encoder(*args, **kwargs):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                with torch.profiler.record_function("docvqa.encoder_including_input_transfers"):
                    start.record()
                    result = execute(*args, **kwargs)
                    end.record()
                durations.append((start, end))
                return result
            encoder.execute_mm_encoder = observe_encoder
        if os.environ.get("DOCVQA_GRIDS") == "1":
            prepare = encoder.prepare_mm_inputs
            def observe_inputs(scheduled):
                hashes, items = prepare(scheduled)
                for identifier, (_, item) in zip(hashes, items):
                    if "image_grid_thw" in item:
                        grids.append({"identifier": identifier, "grid_thw": item["image_grid_thw"].data.tolist()})
                return hashes, items
            encoder.prepare_mm_inputs = observe_inputs
        # The observer sleeps in accept() throughout timed work. Read counters
        # only at phase boundaries, without enabling development HTTP endpoints.
        def snapshots():
            with socket.socket(socket.AF_UNIX) as sock:
                sock.bind("\0" + os.environ["DOCVQA_COUNTER_SOCKET"])
                sock.listen(1)
                while True:
                    conn, _ = sock.accept()
                    with conn:
                        data = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                "allocated_bytes": torch.cuda.memory_allocated(),
                                "reserved_bytes": torch.cuda.memory_reserved(), "observed_grids": list(grids),
                                "profile_encoder_including_transfers_ms":[a.elapsed_time(b) for a,b in durations if b.query()]}
                        if manager:
                            data.update(graph_hits=manager.graph_hits, graph_misses=manager.graph_misses,
                                        encoder_budgets=manager.token_budgets, max_items=manager.max_batch_size)
                        conn.sendall(encode(data))
        threading.Thread(target=snapshots, daemon=True).start()
        payload = {
            "version": vllm.__version__, "runner": classname(runner), "checkpoint": cfg.model_config.model,
            "dtype": str(cfg.model_config.dtype), "attention_backends": sorted({
                classname(group.backend) for group_list in runner.attn_groups for group in group_list}),
            "scheduler": fields(cfg.scheduler_config, "max_num_batched_tokens max_num_scheduled_tokens max_num_seqs max_num_active_seqs enable_chunked_prefill async_scheduling stream_interval"),
            "scheduler_effective_limits": {
                "max_num_scheduled_tokens":cfg.scheduler_config.max_num_scheduled_tokens or cfg.scheduler_config.max_num_batched_tokens,
                "max_num_active_seqs":cfg.scheduler_config.max_num_active_seqs or cfg.scheduler_config.max_num_seqs,
                "encoder_input_budget":cfg.scheduler_config.max_num_encoder_input_tokens,
                "encoder_cache_size":cfg.scheduler_config.encoder_cache_size,
                "provenance":"v0.34.0 v1/core/sched/scheduler.py constructor fallback applied to worker configuration"},
            "cache": fields(cfg.cache_config, "kv_cache_memory_bytes cache_dtype block_size enable_extensible_kv_cache enable_prefix_caching num_gpu_blocks kv_cache_layout"),
            "mm": fields(cfg.model_config.multimodal_config, "mm_processor_cache_gb mm_processor_kwargs"),
            "offload": str(offload), "quantization": cfg.model_config.quantization,
            "linear_methods": methods, "linear_kernels": kernels, "parameter_bytes_by_device": locations,
            "compile": comp, "model_memory_usage_bytes": int(runner.model_memory_usage),
            "native_compile_ranges_before_common_policy": self.native_compile_ranges,
            "cuda_allocated_bytes_after_capture": torch.cuda.memory_allocated(),
            "cuda_reserved_bytes_after_capture": torch.cuda.memory_reserved(),
            "cuda_peak_allocated_bytes_startup": torch.cuda.max_memory_allocated(),
            "capture_time": str(timing), "pin_memory_enabled": torch.empty(1, pin_memory=True).is_pinned(),
        }
        write(Path(os.environ["DOCVQA_RUN_DIR"]) / "worker.json", payload)
        return timing
