"""Boundary-only counters in all runs. Native Python call events only in diagnostic runs."""
import dataclasses
import os
import socket
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import torch
from vllm.compilation.counter import compilation_counter
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.forward_context import get_forward_context, is_forward_context_available

from bench.files import encode, write
from bench.worker import EvidenceWorker
from prefill_graph.observer import config_value


VISION = {"Qwen3_VisionPatchEmbed", "Qwen3_VisionBlock"}
PREFIX = "docvqa.vision_call/"


def runtime_stats():
    from torch._dynamo.utils import counters, guard_failures
    return {"vllm": dataclasses.asdict(compilation_counter),
            "dynamo": {key: {str(k): int(n) for k,n in counters.get(key,{}).items()}
                       for key in ("stats","graph_break","frames")},
            "guard_failure_count": sum(len(items) for items in guard_failures.values())}


def vision_state(modules):
    return {name: {"class": type(m).__name__, "do_not_compile": m.do_not_compile,
                   "compiled_boolean": getattr(m,"compiled",None),
                   "aot_callable_present": getattr(m,"aot_compiled_fn",None) is not None,
                   "aot_loaded_from_disk": getattr(m,"was_aot_compile_fn_loaded_from_disk",None),
                   "compile_tag": getattr(m,"_compile_tag",None), "aot_cache_dir": str(getattr(m,"_aot_cache_dir","")),
                   "aot_artifact": str(getattr(m,"_aot_compilation_path",""))}
            for name,m in modules.items()}


def install_diagnostic(modules, calls):
    # Observe CALL at the decorated function, after its bypass checks. No model
    # function, compiled callable, compiler option, or CUDA kernel is replaced.
    monitor = sys.monitoring
    tool = next(i for i in (3,4,0,1,2,5) if monitor.get_tool(i) is None)
    monitor.use_tool_id(tool,"docvqa-vision-call")
    names = {id(m):name for name,m in modules.items()}
    active = {}

    def on_call(code, offset, target, first):
        frame = sys._getframe(1)
        mod = frame.f_locals.get("self")
        name = names.get(id(mod))
        if name is None:
            return
        if target is getattr(mod,"aot_compiled_fn",None):
            branch = "aot-loaded" if mod.was_aot_compile_fn_loaded_from_disk else "aot-fresh"
        elif target is TorchCompileWithNoGuardsWrapper.__call__:
            branch = "native-compiled-wrapper"
        elif getattr(target,"__func__",target) is getattr(mod.forward,"__func__",mod.forward):
            if mod.do_not_compile:
                branch = "eager-disabled"
            elif is_forward_context_available() and get_forward_context().skip_compiled:
                branch = "eager-skip-compiled"
            else:
                branch = "eager-other"
        else:
            return
        key = f"{type(mod).__name__}/{name}/{branch}/L{frame.f_lineno}"
        scope = torch.profiler.record_function(PREFIX+key)
        scope.__enter__()
        active[id(frame)] = (key,scope)

    def on_return(code, offset, result):
        entry = active.pop(id(sys._getframe(1)),None)
        if entry is not None:
            key,scope=entry
            scope.__exit__(None,None,None)
            calls[key]+=1

    monitor.register_callback(tool,monitor.events.CALL,on_call)
    monitor.register_callback(tool,monitor.events.PY_RETURN,on_return)
    for code in {type(m).__call__.__code__ for m in modules.values()}:
        monitor.set_local_events(tool,code,monitor.events.CALL | monitor.events.PY_RETURN)
    return tool


class EncoderWorker(EvidenceWorker):
    def compile_or_warm_up_model(self):
        runner=self.model_runner
        path=Path(os.environ["DOCVQA_RUN_DIR"])
        write(path/"resolved-config.json",config_value(self.vllm_config))
        native=runner.capture_model
        def capture(*args,**kwargs):
            start=time.perf_counter_ns()
            result=native(*args,**kwargs)
            write(path/"capture.json",{"duration_ns":time.perf_counter_ns()-start,
                  "native_device_delta_bytes":result,"allocated_after":torch.cuda.memory_allocated(),
                  "reserved_after":torch.cuda.memory_reserved()})
            return result
        runner.capture_model=capture
        try:
            result=super().compile_or_warm_up_model()
        finally:
            runner.capture_model=native
        model=runner.get_model()
        modules={n:m for n,m in model.named_modules() if type(m).__name__ in VISION}
        vision=next(m for m in model.modules() if type(m).__name__=="Qwen3_VisionTransformer")
        param=Counter()
        for name,t in model.named_parameters():
            group="vision" if "visual" in name else "head" if "lm_head" in name else "language"
            param[f"{group}/{t.device}/{t.dtype}"]+=t.numel()*t.element_size()
        manager=runner.model_state.encoder_runner.cudagraph_manager
        identity={"vision_attention_backend":str(vision.attn_backend),"parameter_bytes_by_component_device_dtype":dict(param),
                  "encoder_graph_manager_present":manager is not None,"supported_modules":vision_state(modules),
                  "vision_class":type(vision).__name__,"vision_depth":len(vision.blocks)}
        write(path/"vision-identity.json",identity)
        calls=Counter()
        tool=None
        def serve_boundaries():
            nonlocal tool
            with socket.socket(socket.AF_UNIX) as listener:
                listener.bind("\0encoder-"+path.name)
                listener.listen(1)
                while True:
                    conn,_=listener.accept()
                    with conn:
                        action=conn.recv(30).decode()
                        try:
                            if action=="arm" and tool is None:
                                if os.environ.get("DOCVQA_PROFILE")!="1":
                                    raise ValueError("Call tracing is restricted to diagnostic jobs")
                                tool=install_diagnostic(modules,calls)
                            comp=self.vllm_config.compilation_config
                            data={"stats":runtime_stats(),"vision":vision_state(modules),"diagnostic_tool":tool,
                                  "calls":dict(calls),"encoder_compile_seconds":comp.encoder_compilation_time,
                                  "decoder_compile_seconds":comp.compilation_time,
                                  "encoder_graph_manager_present":manager is not None}
                        except Exception as error:
                            data={"error":repr(error)}
                        conn.sendall(encode(data))
        threading.Thread(target=serve_boundaries,daemon=True).start()
        return result
