"""Run the frozen NVFP4 harness with the verified single-architecture wheel environment."""
import copy
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import psutil

from bench.files import ART, ROOT, file_hash, jsonl, read, rel, rows, write
from bench.study import gate
from matched_profile.analysis import valid_request_clock, wire
from nvfp4 import collect, results
from nvfp4.analysis import trace
from nvfp4.plan import checked
from .packages import TARGET, cache_files

PREVIOUS = ART/"nvfp4/20261125T073028Z-fcedb321a1"


def seal(c, plan):
    assert not (c/"plan.json").exists()
    for name in ("provenance/snapshot.json", "runtime/setup/serve-help.txt"):
        dst = c/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PREVIOUS/name, dst)
    write(c/"plan.json", plan)
    write(c/"plan-seal.json", {"sha256": file_hash(c/"plan.json")})


def initialize(c):
    old = checked(PREVIOUS)
    assert file_hash(c/"packages/before-freeze.txt") == old["packages_sha256"]
    assert read(c/"packages/load-proof.json")["is_aot"]
    plan = copy.deepcopy(old)
    plan["campaign"] = c.name
    plan["packages_sha256"] = file_hash(c/"packages/after-freeze.txt")
    suffix = c.name.split("-")[-1]
    for job in plan["jobs"]:
        job["id"] = job["id"].rsplit("-", 1)[0]+"-"+suffix
    for name in ("campaign.py", "packages.py"):
        ref = "nvfp4_recovery/"+name
        plan["source"][ref] = file_hash(ROOT/ref)
    for ref in plan["source"]:
        dst = c/"source"/ref
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/ref, dst)
    for name, sha in old["preflight_sha256"].items():
        assert file_hash(PREVIOUS/name) == sha
    for spec in plan["instances"].values():
        assert file_hash(ROOT/spec["file"]) == spec["sha256"]
    plan["recovery"] = {"parent_plan": rel(PREVIOUS/"plan.json"), "parent_sha256": file_hash(PREVIOUS/"plan.json"),
        "preflight_root": rel(PREVIOUS), "loader_proof": rel(c/"packages/load-proof.json"),
        "variant": "historical Q1 and N1, matching 0.7.3+cu130 shim and SM120f provider installed for both",
        "backend": "automatic only; keep the previous selected FlashInfer CUTLASS implementation",
        "before_profile_gate": "Separate N1 first-request smoke, verified worker ELF and real-batch native execution, then original Q1-off and N1-off 20-page quality and integrity gate before matched profiling.",
        "smoke": "First frozen development instance, fresh separate process, profiler enabled for actual execution proof, no client warmups. Excluded from all comparison timings.",
        "operational_observer": "Before warmup in each arm, read only the launcher's own process tree and target-library mappings, outside client clocks."}
    plan["backend_rule"] = plan["recovery"]["backend"]
    write(c/"requested-diff.json", {
        "packages": read(c/"packages/package-diff.json"), "config_and_order_equal_to_archived_plan": plan["configs"] == old["configs"],
        "unchanged_manifest_hashes": plan["instances"], "pins": plan["pins"], "warmup": plan["warmup"],
        "guardrail": plan["guardrail"], "recovery": plan["recovery"]})
    seal(c, plan)
    smoke = c/"smoke"
    spec = plan["instances"]["0"]
    item = rows(ROOT/spec["file"])[0]
    path = smoke/"instance.jsonl"
    jsonl(path, [item])
    sp = copy.deepcopy(plan)
    sp.update(campaign=smoke.name, instances={"0":{"file": rel(path),"sha256": file_hash(path),"count": 1,
        "scheduled_prompt_tokens": item["expected_prompt_tokens"]}}, jobs=[{"id":"smoke-N1-"+suffix, "arm":"N1","pair":0,"profile":True}])
    sp["warmup"]["concurrencies"] = []
    seal(smoke, sp)


def run_job(c, directory, job):
    original = collect.policy
    loader = read(c/"packages/load-proof.json")
    lib = Path(loader["path"])
    def observe(path, cfg, worker, plan, arm):
        startup = read(path/"startup.json")
        parent = psutil.Process(startup["launcher_pid"])
        mapped = {}
        for member in [parent, *parent.children(recursive=True)]:
            try:
                if os.getpgid(member.pid) != startup["process_group"]:
                    continue
                matches = [line for line in Path(f"/proc/{member.pid}/maps").read_text().splitlines()
                           if line.rstrip().endswith(str(lib))]
                mapped[str(member.pid)] = {"name":member.name(), "target_maps":matches,
                                           "loader_parent": member.ppid()}
            except (FileNotFoundError, ProcessLookupError, psutil.NoSuchProcess):
                continue
        witness = any(r["target_maps"] for r in mapped.values())
        log = (path/"server.log").read_text(errors="replace")
        local_jit = [line for line in log.splitlines() if f"Building JIT module {TARGET}" in line]
        match = cache_files() == read(c/"packages/before.json")["jit_files"]
        write(path/"worker-library-maps.json", {"target":str(lib),"sha256":file_hash(lib),"inode":lib.stat().st_ino,
                "processes":mapped,"has_target":witness,"same_target_as_wheel":file_hash(lib)==loader["sha256"],
                "prior_target_build_files_unchanged":match,"target_local_build_messages":local_jit})
        if arm == "N1":
            assert witness and match and not local_jit and lib.stat().st_ino == loader["inode"]
            assert read(path/"module-identity.json")["nvfp4_language_kernels"] == {"FlashInferCutlassNvFp4LinearKernel":144}
        original(path, cfg, worker, plan, arm)
    with patch.object(collect, "policy", observe):
        collect.run(directory, job)


def check_smoke(c):
    d = c/"smoke"
    plan = checked(d)
    path = d/"runs"/plan["jobs"][0]["id"]
    dest = d/"analysis"
    dest.mkdir(exist_ok=True)
    records = rows(path/"measured/requests.jsonl")
    r, = records
    s, = rows(path/"scores.jsonl")
    tr = trace(path, dest, records, "N1")
    checks = {"completed": r["status"]=="completed", "wire": wire(r)[0], "clock": valid_request_clock(r),
              "scored": s["outcome_anls"] == s["outcome_em"] == 1,
              "library_mapped": read(path/"worker-library-maps.json")["has_target"],
              "native_real_batch": tr["verified"], "profile_brackets": all(v["encloses_all_client_lifetimes"] for v in tr["trace"]["clocks"].values())}
    write(d/"gate.json", {"passed": all(checks.values()),"checks":checks, "page":r["page_id"],"answer":r["answer"],
                           "prompt_tokens":r["prompt_tokens"],"output_tokens":r["output_tokens"],"scores":s})
    return all(checks.values())


def check_off(c):
    plan = checked(c)
    outcomes = {}
    for job in plan["jobs"][:2]:
        result, path = results.observed(c, plan, job)
        outcomes[job["arm"]] = result
    q, n = [outcomes[a] for a in ("Q1","N1")]
    controls = results.config_diff(c, "dev-off", c/"runs"/q["directory"], c/"runs"/n["directory"])
    checks = {"off_quality":gate(q["summary"], n["summary"], plan["guardrail"]), "controls":controls,
              "off_integrity":all(all(r["checks"].values()) for r in outcomes.values()),
              "off_warmed":all(r["steady"] for r in outcomes.values()),
              "smoke_native_execution":read(c/"smoke/gate.json")["passed"]}
    write(c/"off-gate.json", {"passed":all(checks.values()), "checks":checks, "guardrail":plan["guardrail"],
                              "summaries":{arm:r["summary"] for arm,r in outcomes.items()}})
    return all(checks.values())


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    c = Path(sys.argv[1]).resolve()
    action = sys.argv[2]
    if action == "init":
        initialize(c)
        return
    if action in ("smoke", "check-smoke"):
        if action == "smoke":
            run_job(c, c/"smoke", checked(c/"smoke")["jobs"][0])
        if not check_smoke(c):
            raise SystemExit("See smoke/gate.json")
        return
    if action == "check-off":
        if not check_off(c):
            raise SystemExit("See off-gate.json")
        return
    plan = checked(c)
    assert read(c/"smoke/gate.json")["passed"]
    for idx in [int(x) for x in action.split(",")]:
        job = plan["jobs"][idx-1]
        if idx > 2:
            assert read(c/"off-gate.json")["passed"]
        if idx > 4:
            assert read(c/"development-gate.json")["passed"]
        run_job(c, c, job)


if __name__ == "__main__":
    main()
