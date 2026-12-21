"""Freeze the new configurations and verify their lineage before inference."""
import copy
import importlib.metadata as md
import platform
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from bench import server
from bench.data import verify
from bench.files import ART, DATA, ROOT, digest, encode, file_hash, keyed, read, rel, rows, write
from bench.score import sanity
from encoder_compile import plan as original
from matched_profile.analysis import payload_matches
from matched_profile.plan import check_source, load_plan
from .policy import ARMS, E, ENDPOINT, FLAG, Q, WORKER, configurations

HERE = Path(__file__).resolve().parent
BASE = ART / "encoder-compile-compatible"
OLD = ART / "encoder-compile/20261125T035535Z-ca953e4e5f"
HANDOFF = ROOT / "CODEX_HANDOFF_ENCODER_COMPILATION_REPAIR.md"
OLD_HANDOFF = ROOT / "CODEX_HANDOFF_ENCODER_COMPILATION (1).md"


def differences(q, e):
    return {key: {Q: sides["Q1"], E: sides["E1"]} for key,sides in original.diff(q,e).items()}


def inventory():
    result = original.inventory()
    result["blocked_campaign"] = {rel(p): file_hash(p) for p in sorted(OLD.rglob("*")) if p.is_file()}
    result["blocked_source_and_handoff"] = {rel(p): file_hash(p) for p in
        [*sorted((ROOT/"encoder_compile").glob("*.py")), OLD_HANDOFF, ROOT/"tests/test_encoder_compile.py"]}
    return result


def collection_sources():
    files = [HERE/n for n in ("policy.py", "worker.py", "plan.py", "collection.py")]
    files += [ROOT/"encoder_compile"/n for n in ("collect.py", "worker.py", "plan.py")]
    return {rel(p): file_hash(p) for p in files}


def initialize():
    import torch
    import vllm
    from vllm._version import commit_id
    parent = original.checked(OLD)
    assert read(OLD/"verification.json")["passed"]
    assert file_hash(OLD_HANDOFF) == read(OLD/"verification.json")["handoff_sha256"]
    env = read(OLD/"environment.json")
    site = Path(vllm.__file__).parent
    hashes = {name: file_hash(site/name) for name in env["installed_sha256"]}
    assert hashes == env["installed_sha256"] and commit_id == env["wheel_commit"]
    assert md.version("vllm") == env["vllm"] == "0.34.0" and torch.version.cuda == env["cuda"]
    assert platform.python_version()=="3.12.3" and torch.__version__==env["torch"]
    machine=server.gpu()
    assert "5090" in machine["device"] and "610.88" in machine["device"]
    counts=verify()
    assert counts==parent["workload"] and counts["evaluation_documents"]==171
    sanity()
    historic=parent["configs"]["Q1"]
    configs=configurations(historic)
    raw=differences(configs[Q], configs[E])
    assert set(raw)=={"condition","compile."+FLAG}
    assert set(differences(historic,configs[Q]))=={"condition","runtime.decoder_compile_range_endpoints","compile."+FLAG}
    assert configs[Q]["budget"]==configs[E]["budget"]==ENDPOINT
    inputs=rows(OLD/"inputs.jsonl")
    pages=keyed(rows(DATA/"dev_manifest.jsonl")+rows(DATA/"eval_manifest.jsonl"))
    assert all(payload_matches(item,pages[item["sample_id"]],historic["contract"]) for item in inputs)
    nonce=uuid.uuid4().hex[:10]
    campaign=BASE/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+nonce)
    campaign.mkdir(parents=True,exist_ok=False)
    print(rel(campaign),flush=True)
    (campaign/"runtime/setup").mkdir(parents=True)
    shutil.copyfile(ART/"setup/serve-help.txt",campaign/"runtime/setup/serve-help.txt")
    shutil.copyfile(OLD/"inputs.jsonl",campaign/"inputs.jsonl")
    os_info={**env,"gpu":machine,"python":sys.version,"installed_vllm_root":str(site),
             "installed_sha256":hashes,"wheel_commit":commit_id}
    write(campaign/"environment.json",os_info)
    source=collection_sources()
    for name in source:
        target=campaign/"source"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
    jobs=[]
    for i,job in enumerate(parent["jobs"],1):
        arm=Q if job["arm"]=="Q1" else E
        jobs.append({**job,"arm":arm,"id":f"{i:02d}-{arm}-{'on' if job['profile'] else 'off'}-{nonce}"})
    controls=copy.deepcopy(parent["common_controls"])
    controls["compile"]["compile_ranges_endpoints"]=[ENDPOINT]
    identity=copy.deepcopy(parent["identity"])
    identity["worker_identity"]["compile"]["compile_ranges_endpoints"]=[ENDPOINT]
    plan={k:parent[k] for k in ("matrix_sha256","packages_sha256","benchmark_source_sha256","input_sha256","orders",
                                "seeds","warmup","workload","concurrency","guardrail","protocol","development_gate")}
    plan.update(campaign=campaign.name, namespace=BASE.name, arms=list(ARMS), configs=configs, jobs=jobs, common_controls=controls,
                identity=identity, endpoint=ENDPOINT, worker=WORKER, source=source, handoff_sha256=file_hash(HANDOFF),
                archived_campaign=rel(OLD), archived_plan_sha256=file_hash(OLD/"plan.json"),
                historical_handoff_sha256=file_hash(OLD_HANDOFF), environment_sha256=file_hash(campaign/"environment.json"),
                requested_diff={k:v for k,v in raw.items() if k!="condition"}, complete_requested_diff=raw,
                expected_resolved_treatment={"compilation_config."+FLAG:{Q:False,E:True}},
                derived_differences=["Native cache paths and dependency inventory", "Runtime encoder/decoder compiler timings",
                    "CustomOp occurrence counters for identical op selections", "Run-specific IDs, object addresses and profiler paths",
                    "In encoder PiecewiseBackend instances only, native code extends the final range to 2147483647."],
                worker_policy="serve passes the sealed runtime decoder_compile_range_endpoints to EvidenceWorker. It assigns [2048], equal to native resolution, before init_device and load_model. The historical worker used a common 8192 shape domain across scheduler budgets.",
                acceptance=parent["acceptance"].split(" Adopt only")[0]+" Compare only the two C2048 arms; keep historical Q1 incumbent. Repetitions are averaged within each page, then documents are resampled with page weights. No speed threshold at development.",
                scope="Fixed-set follow-up, desktop-shared RTX 5090. No bridge to the 8192-endpoint incumbent.")
    write(campaign/"requested-diff.json",{"primary_serving":plan["requested_diff"],"including_arm_label":raw,
          "historical_to_new_control":original.diff(historic,configs[Q]),"historical_to_control_column_meanings":["archived Q1","Q1-C2048"]})
    write(campaign/"plan.json",plan)
    write(campaign/"plan-seal.json",{"sha256":file_hash(campaign/"plan.json")})
    print("Verifying all protected historical files before launching.",flush=True)
    inv=inventory()
    old_inv=read(OLD/"preservation-before.json")
    assert all(inv[group]==old for group,old in old_inv.items())
    assert all(file_hash(ROOT/p)==h for p,h in read(OLD/"run-evidence-sha256.json").items())
    assert all(file_hash(ROOT/p)==h for p,h in read(OLD/"verification.json")["derived_sha256"].items())
    write(campaign/"preservation-before.json",inv)
    return campaign


def checked(campaign):
    p=read(campaign/"plan.json")
    assert file_hash(campaign/"plan.json")==read(campaign/"plan-seal.json")["sha256"]
    assert file_hash(campaign/"inputs.jsonl")==p["input_sha256"] and file_hash(HANDOFF)==p["handoff_sha256"]
    assert (campaign/"preservation-before.json").is_file()
    check_source(load_plan())
    return p
