"""Capture the actual policy at construction, before init_device and load_model."""
import json
import os
from pathlib import Path

from bench.files import file_hash, read, write
from encoder_compile.worker import EncoderWorker
from prefill_graph.observer import config_value
from .policy import FLAG, validate_boundary


class CompatibleWorker(EncoderWorker):
    def __init__(self, *args, **kwargs):
        # EvidenceWorker applies DOCVQA_COMPILE_RANGES from this arm's frozen
        # runtime. Historical launches continue to use their own 8192 policy.
        super().__init__(*args, **kwargs)
        path = Path(os.environ["DOCVQA_RUN_DIR"])
        proto = read(path / "protocol.json")
        cfg = config_value(self.vllm_config)
        comp = cfg["compilation_config"]
        policy = {k: comp[k] for k in (FLAG, "cudagraph_mm_encoder", "mode", "cudagraph_mode",
                  "prefill_cudagraph_capture_token_sizes", "decode_cudagraph_capture_request_sizes")}
        policy.update(campaign=path.parents[1].name, arm=proto["arm"], run=path.name,
                      boundary="after all benchmark worker endpoint assignments, before init_device and load_model",
                      native_endpoints=self.native_compile_ranges,
                      requested_worker_endpoints=json.loads(os.environ["DOCVQA_COMPILE_RANGES"]),
                      effective_shared_endpoints=comp["compile_ranges_endpoints"],
                      scheduler_budget=cfg["scheduler_config"]["max_num_batched_tokens"],
                      plan_sha256=proto["plan_sha256"])
        write(path / "pre-model-config.json", cfg)
        policy["config_sha256"] = file_hash(path / "pre-model-config.json")
        write(path / "pre-model-policy.json", policy)
        validate_boundary(policy)

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        path = Path(os.environ["DOCVQA_RUN_DIR"])
        write(path / "final-worker-config.json", config_value(self.vllm_config))
        return result
