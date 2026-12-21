import os
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

from bench.files import read, write
from encoder_compile_compatible.policy import Q, E, configurations


@dataclass
class Compiler:
    compile_mm_encoder: bool
    compile_ranges_endpoints: list = field(default_factory=lambda:[2048])
    cudagraph_mm_encoder: bool = False
    mode: str = "CompilationMode.VLLM_COMPILE"
    cudagraph_mode: str = "CUDAGraphMode.FULL_AND_PIECEWISE"
    prefill_cudagraph_capture_token_sizes: list = field(default_factory=lambda:[1,2,4,8])
    decode_cudagraph_capture_request_sizes: list = field(default_factory=lambda:[1,2,3,4])


@dataclass
class Scheduler:
    max_num_batched_tokens: int = 2048


@dataclass
class Config:
    compilation_config: Compiler
    scheduler_config: Scheduler = field(default_factory=Scheduler)


class CompatibleEndpoint(unittest.TestCase):
    def test_requested_treatment_and_historical_isolation(self):
        from encoder_compile_compatible.plan import differences
        old={"condition":"Q1","compile":{"retained":"value"},"runtime":{"decoder_compile_range_endpoints":[8192]}}
        arms=configurations(old)
        self.assertEqual(old["runtime"]["decoder_compile_range_endpoints"],[8192])
        self.assertEqual(set(differences(arms[Q],arms[E])),{"condition","compile.compile_mm_encoder"})
        self.assertEqual(arms[Q]["compile"]["retained"],"value")

    def test_actual_worker_constructor_before_model_initialization(self):
        from bench.worker import EvidenceWorker, Worker
        from encoder_compile_compatible.worker import CompatibleWorker
        def init(worker, cfg):
            worker.vllm_config=cfg
        with patch.object(Worker,"__init__",init), tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"campaign/runs/test-worker"
            for arm in (Q,E):
                write(path/"protocol.json",{"arm":arm,"plan_sha256":"test"})
                cfg=Config(Compiler(arm==E))
                with patch.dict(os.environ,DOCVQA_RUN_DIR=str(path),DOCVQA_COMPILE_RANGES="[2048]"):
                    CompatibleWorker(cfg)
                self.assertEqual(read(path/"pre-model-policy.json")["effective_shared_endpoints"],[2048])
                cfg.scheduler_config.max_num_batched_tokens=1024
                with patch.dict(os.environ,DOCVQA_RUN_DIR=str(path),DOCVQA_COMPILE_RANGES="[2048]"), self.assertRaises(ValueError):
                    CompatibleWorker(cfg)
            with patch.dict(os.environ,DOCVQA_RUN_DIR=str(path),DOCVQA_COMPILE_RANGES="[8192]"):
                cfg=Config(Compiler(True))
                with self.assertRaises(ValueError):
                    CompatibleWorker(cfg)
                historical=Config(Compiler(False))
                EvidenceWorker(historical)
                self.assertEqual(historical.compilation_config.compile_ranges_endpoints,[8192])
