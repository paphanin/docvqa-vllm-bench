"""The only serving treatment is the encoder compiler flag."""
import copy

Q = "Q1-C2048"
E = "E1-C2048"
ARMS = (Q, E)
FLAG = "compile_mm_encoder"
ENDPOINT = 2048
WORKER = "encoder_compile_compatible.worker.CompatibleWorker"


def configurations(historical):
    arms = {}
    for arm in ARMS:
        cfg = copy.deepcopy(historical)
        cfg["condition"] = arm
        cfg["runtime"]["decoder_compile_range_endpoints"] = [ENDPOINT]
        cfg["compile"][FLAG] = arm == E
        arms[arm] = cfg
    return arms


def validate_boundary(policy):
    arm = policy["arm"]
    expected = {"native_endpoints": [ENDPOINT], "requested_worker_endpoints": [ENDPOINT],
                "effective_shared_endpoints": [ENDPOINT], "scheduler_budget": ENDPOINT,
                FLAG: arm == E, "cudagraph_mm_encoder": False,
                "mode": "CompilationMode.VLLM_COMPILE", "cudagraph_mode": "CUDAGraphMode.FULL_AND_PIECEWISE",
                "prefill_cudagraph_capture_token_sizes": [1, 2, 4, 8],
                "decode_cudagraph_capture_request_sizes": [1, 2, 3, 4]}
    bad = {k: {"expected": v, "observed": policy.get(k)} for k,v in expected.items() if policy.get(k) != v}
    if arm not in ARMS or not policy["campaign"] or bad:
        raise ValueError(f"Invalid pre-model worker configuration for {arm}: {bad}")
