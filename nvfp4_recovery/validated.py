"""Read the pinned compressed-tensors packed-weight alias in the comparison evidence check."""
import copy
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

from bench.files import DATA, ROOT, file_hash, keyed, read, rel, rows, write
from bench.score import score
from matched_profile.analysis import valid_request_clock, wire
from nvfp4 import collect
from nvfp4.analysis import trace
from nvfp4.plan import checked
from .campaign import check_off, run_job, seal


def initialize(c):
    d = c/"comparison"
    original = c/"smoke/runs"/checked(c/"smoke")["jobs"][0]["id"]
    assert read(original/"outcome.json")["error"] == "KeyError('weight')" and not (original/"measured").exists()
    amendment = {"original_attempt": rel(original), "previous_plan": rel(c/"plan.json"),
        "previous_smoke_plan": rel(c/"smoke/plan.json"), "measured_at_original_stop": 0,
        "observation": "All 144 real compressed-tensors modules reported uint8 weight_packed. The pinned scheme registers weight as an alias of the same object; named_parameters removes duplicate objects.",
        "correction": "Verify actual packed weights, scales, shapes, CUDA placement and W4A4 on all 144 entries. Expose that validated alias in memory to the historical checker. Preserve the original worker ledger, serving implementation, graph path, scoring, measurements and thresholds.",
        "effective_checkpoint_or_serving_diff": {}, "policy_file": rel(ROOT/"nvfp4_recovery/validated.py"),
        "extra_startup": "The first premeasurement smoke startup warmed the shared on-disk caches, including trtllm_utils. Both arms have access to the resulting environment."}
    write(c/"observer-amendment.json", amendment)
    for src, dst in ((c,d), (c/"smoke",d/"smoke")):
        plan = copy.deepcopy(checked(src))
        plan["campaign"] = c.name+"-validated"+("-smoke" if dst.name=="smoke" else "")
        plan["source"]["nvfp4_recovery/validated.py"] = file_hash(ROOT/"nvfp4_recovery/validated.py")
        plan["observer_amendment"] = {"record":rel(c/"observer-amendment.json"),"sha256":file_hash(c/"observer-amendment.json")}
        if dst.name == "smoke":
            plan["jobs"][0]["id"] += "-validated"
        seal(dst,plan)
    shutil.copyfile(ROOT/"nvfp4_recovery/validated.py",c/"source/nvfp4_recovery/validated.py")


def with_alias(c, d, job):
    original = collect.policy
    def policy(path, cfg, worker, plan, arm):
        if arm == "Q1":
            return original(path, cfg, worker, plan, arm)
        file = path/"module-identity.json"
        ledger = read(file)
        quant = {k:r for k,r in ledger["modules"].items() if r["scheme"]}
        assert len(quant) == 144
        for name, row in quant.items():
            assert name.startswith("language_model.") and row["kernel"].endswith(".FlashInferCutlassNvFp4LinearKernel")
            assert row["use_a16"] is False and row["group_size"] == 16
            pars = row["parameters"]
            packed = pars["weight_packed"]
            assert packed["dtype"] == "torch.uint8" and packed["device"] == "cuda:0"
            assert len(packed["shape"]) == 2 and pars["weight_scale"]["dtype"] == "torch.float8_e4m3fn"
            assert all(pars[k]["shape"]==[] and pars[k]["dtype"]=="torch.float32" for k in
                        ("alpha","input_global_scale","input_global_scale_inv","weight_global_scale"))
            assert "weight" not in pars or pars["weight"] == packed
            pars["weight"] = packed
        write(path/"packed-weight-validation.json", {"raw_ledger_sha256":file_hash(file),"validated_layers":len(quant),
            "recorded_name":"weight_packed","runtime_alias":"weight","source":"vllm.model_executor.utils.move_parameter"})
        # Provide only the native alias to the archived evidence checker, outside the worker.
        with patch.object(collect, "read", lambda p: ledger if p == file else read(p)):
            original(path, cfg, worker, plan, arm)
    with patch.object(collect, "policy", policy):
        run_job(c,d,job)


def smoke_gate(d):
    plan = checked(d)
    path = d/"runs"/plan["jobs"][0]["id"]
    dest = d/"analysis"
    dest.mkdir(exist_ok=True)
    records = rows(path/"measured/requests.jsonl")
    r, = records
    observed, = rows(path/"scores.jsonl")
    expected = keyed(rows(DATA/"dev_manifest.jsonl"))[r["page_id"]]
    actual, = score([expected],records)
    proof = trace(path,dest,records,"N1")
    checks = {"completed":r["status"]=="completed","wire":wire(r)[0],"clock":valid_request_clock(r),
              "score_regenerated":all(observed[k]==v for k,v in actual.items()),
              "library_mapped":read(path/"worker-library-maps.json")["has_target"],
              "native_real_batch":proof["verified"], "profile_brackets":all(v["encloses_all_client_lifetimes"] for v in proof["trace"]["clocks"].values())}
    write(d/"gate.json", {"passed":all(checks.values()), "checks":checks,"page":r["sample_id"],"answer":r["answer"],
          "accepted_answers":expected["answers"],"prompt_tokens":r["prompt_tokens"],"output_tokens":r["output_tokens"],"scores":actual})
    return all(checks.values())


def main():
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    c = Path(sys.argv[1]).resolve()
    action = sys.argv[2]
    d = c/"comparison"
    if action=="init":
        initialize(c)
    elif action in ("smoke","check-smoke"):
        if action=="smoke":
            with_alias(c,d/"smoke",checked(d/"smoke")["jobs"][0])
        if not smoke_gate(d/"smoke"):
            raise SystemExit("See comparison/smoke/gate.json")
    elif action=="check-off":
        if not check_off(d):
            raise SystemExit("See comparison/off-gate.json")
    else:
        assert read(d/"smoke/gate.json")["passed"]
        jobs = checked(d)["jobs"]
        for idx in [int(n) for n in action.split(",")]:
            if idx>2:
                assert read(d/"off-gate.json")["passed"]
            if idx>4:
                assert read(d/"development-gate.json")["passed"]
            with_alias(c,d,jobs[idx-1])


if __name__=="__main__":
    main()
