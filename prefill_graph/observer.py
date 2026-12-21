"""Observe the existing V2 worker, keeping its dispatcher and model forwards intact."""
import dataclasses
import enum
import os
import socket
import threading
import time
from collections import Counter
from pathlib import Path

import torch
from vllm.compilation.cuda_graph import CUDAGraphWrapper
from vllm.v1.utils import compute_iteration_details

from bench.files import encode, write
from bench.worker import EvidenceWorker


def config_value(value):
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if dataclasses.is_dataclass(value):
        return {f.name: config_value(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): config_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [config_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((config_value(v) for v in value), key=str)
    if hasattr(value, "to_dict"):
        return config_value(value.to_dict())
    return str(value)


STEP_FIELDS = ("prefill_requests", "prefill_tokens", "decode_requests", "decode_tokens",
               "dispatch_requests", "dispatch_tokens", "mode", "padded_tokens", "descriptor_requests",
               "uniform_token_count", "max_query_len", "active_loras", "microbatches", "replay_marker")


class CoverageWorker(EvidenceWorker):
    def compile_or_warm_up_model(self):
        runner = self.model_runner
        path = Path(os.environ["DOCVQA_RUN_DIR"])
        write(path / "resolved-config.json", config_value(self.vllm_config))
        native_capture = runner.capture_model

        def measure_capture(*args, **kwargs):
            start_bytes = torch.cuda.memory_allocated()
            start = time.perf_counter_ns()
            try:
                device_bytes = native_capture(*args, **kwargs)
            except BaseException as error:
                write(path / "capture-failure.json", {"elapsed_ns": time.perf_counter_ns()-start,
                      "allocated_before": start_bytes, "allocated_at_failure": torch.cuda.memory_allocated(),
                      "error": repr(error)})
                raise
            write(path / "capture.json", {"duration_ns": time.perf_counter_ns()-start,
                  "native_device_memory_change_bytes": device_bytes, "allocated_before": start_bytes,
                  "allocated_after": torch.cuda.memory_allocated(), "reserved_after": torch.cuda.memory_reserved()})
            return device_bytes

        runner.capture_model = measure_capture
        try:
            result = super().compile_or_warm_up_model()
        finally:
            runner.capture_model = native_capture

        manager = runner.cudagraph_manager
        graphs = {}
        counts = Counter()
        for descriptor, graph in manager.graphs.items():
            key = (descriptor.cg_mode.name, descriptor.num_tokens)
            counts[key] += 1
            graphs[key] = graph
        for wrapper in list(CUDAGraphWrapper._all_instances):
            if wrapper.runtime_mode.name == "PIECEWISE":
                for descriptor, entry in wrapper.concrete_cudagraph_entries.items():
                    if entry.cudagraph is not None:
                        key = ("PIECEWISE", descriptor.num_tokens)
                        counts[key] += 1
                        graphs.setdefault(key, entry.cudagraph)
        inventory = [{"mode": k[0], "tokens": k[1], "instantiated_objects": counts[k],
                      "observed_object_has_graph_exec": bool(graphs[k]._has_graph_exec)} for k in sorted(graphs)]
        write(path / "captured-objects.json", inventory)
        for key, graph in graphs.items():
            # One real graph object per shape is sufficient to witness a batch replay.
            # The remaining piecewise segments carry no callback overhead.
            def mark(_graph, shape=key):
                self._last_replay = shape
            graph.register_replay_end_hook(mark)

        self._dispatch = None
        self._last_replay = None
        self._steps = []
        dispatch = manager.dispatch

        def observe_dispatch(num_reqs, num_tokens, *args, **kwargs):
            chosen = dispatch(num_reqs, num_tokens, *args, **kwargs)
            self._dispatch = (num_reqs, num_tokens, chosen)
            return chosen

        manager.dispatch = observe_dispatch
        # Copy CPU-only observations on demand at idle workload boundaries.
        def read_steps():
            with socket.socket(socket.AF_UNIX) as listener:
                listener.bind("\0prefill-" + path.name)
                listener.listen(1)
                while True:
                    conn, _ = listener.accept()
                    with conn:
                        conn.sendall(encode({"fields": STEP_FIELDS, "rows": list(self._steps)}))

        threading.Thread(target=read_steps, daemon=True).start()
        return result

    def execute_model(self, scheduler_output):
        output = super().execute_model(scheduler_output)
        if getattr(self, "_dispatch", None) is not None and scheduler_output.total_num_scheduled_tokens:
            n, t, desc = self._dispatch
            details = compute_iteration_details(scheduler_output)
            self._steps.append((details.num_ctx_requests, details.num_ctx_tokens, details.num_generation_requests,
                                details.num_generation_tokens, n, t, desc.cg_mode.name, desc.num_tokens,
                                desc.num_reqs, desc.uniform_token_count, desc.max_query_len, desc.num_active_loras,
                                desc.num_ubatches, self._last_replay))
            self._dispatch = self._last_replay = None
        return output
