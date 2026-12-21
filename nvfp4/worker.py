"""Observe the historical 8192 worker policy, native modules, actual graphs and image execution."""
import os
import socket
import threading
from collections import Counter
from pathlib import Path

import torch

from bench.files import encode, write
from bench.worker import classname
from encoder_compile.worker import runtime_stats
from prefill_graph.observer import CoverageWorker, config_value


class NVWorker(CoverageWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.evidence = Path(os.environ["DOCVQA_RUN_DIR"])
        cfg = config_value(self.vllm_config)
        write(self.evidence/"pre-model-config.json",cfg)
        comp = cfg["compilation_config"]
        assert comp["compile_ranges_endpoints"]==[8192] and cfg["scheduler_config"]["max_num_batched_tokens"]==2048
        assert not comp["compile_mm_encoder"] and not comp["cudagraph_mm_encoder"]

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        runner = self.model_runner
        model = runner.get_model()
        enc = runner.model_state.encoder_runner
        cfg = self.vllm_config
        write(self.evidence/"final-worker-config.json",config_value(cfg))
        modules = {}
        language = Counter()
        for name, mod in model.named_modules():
            params = {k:{"dtype":str(t.dtype),"shape":list(t.shape),"device":str(t.device)}
                      for k,t in mod.named_parameters(recurse=False)}
            if not params:
                continue
            method = getattr(mod,"quant_method",None)
            scheme = getattr(mod,"scheme",None)
            kernel = getattr(scheme,"kernel",None)
            row = {"class":classname(mod),"parameters":params,
                   "method":classname(method) if method else None,"scheme":classname(scheme) if scheme else None,
                   "kernel":classname(kernel) if kernel else None,"use_a16":getattr(scheme,"use_a16",None),
                   "group_size":getattr(scheme,"group_size",None)}
            if scheme is not None and kernel is not None and "visual" not in name:
                language[type(kernel).__name__] += 1
            modules[name] = row
        vision = next(m for m in model.modules() if type(m).__name__=="Qwen3_VisionTransformer")
        storage = {}
        for t in list(model.parameters())+list(model.buffers()):
            s=t.untyped_storage()
            storage[(str(t.device),s.data_ptr())]=s.nbytes()
        write(self.evidence/"module-identity.json",{"modules":modules,"nvfp4_language_kernels":language,
              "unique_model_parameter_and_buffer_storage_bytes":sum(storage.values()),"vision_attention":str(vision.attn_backend),
              "encoder_graph_manager":enc.cudagraph_manager is not None,
              "vision_do_not_compile":{n:m.do_not_compile for n,m in model.named_modules()
                                       if type(m).__name__ in {"Qwen3_VisionBlock","Qwen3_VisionPatchEmbed"}}})
        counts=Counter()
        original=enc.execute_mm_encoder
        def observe_images(mm_kwargs):
            outputs=original(mm_kwargs)
            counts["encoder_calls"]+=1
            counts["executed_image_items"]+=sum(modality=="image" for modality,_ in mm_kwargs)
            counts["returned_items"]+=len(outputs)
            return outputs
        enc.execute_mm_encoder=observe_images
        self.image_counts=counts
        def snapshots():
            with socket.socket(socket.AF_UNIX) as listener:
                listener.bind("\0nvfp4-"+self.evidence.name)
                listener.listen(1)
                while True:
                    conn,_=listener.accept()
                    with conn:
                        conn.sendall(encode({"images":dict(counts),"compiler":runtime_stats(),
                                      "encoder_compile_seconds":cfg.compilation_config.encoder_compilation_time,
                                      "decoder_compile_seconds":cfg.compilation_config.compilation_time}))
        threading.Thread(target=snapshots, daemon=True).start()
        return result

    def execute_model(self,scheduler_output):
        if hasattr(self,"image_counts"):
            self.image_counts["scheduled_encoder_items"]+=sum(map(len,scheduler_output.scheduled_encoder_inputs.values()))
        return super().execute_model(scheduler_output)
