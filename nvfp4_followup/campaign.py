"""Seal and run the independent unprofiled follow-up through the recovered serving harness."""
import importlib.metadata as md
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from bench.files import ART, DATA, ROOT, atomic, file_hash, keyed, read, rel, rows, write
from nvfp4.plan import checked, inventory

RECOVERY = ART/"nvfp4/20261125T094600Z-recovery01"
BLOCKED = ART/"nvfp4/20261125T073028Z-fcedb321a1"


def archive(c, finish):
    inventory(c,finish)
    historical = {rel(p):file_hash(p) for base in (RECOVERY,BLOCKED) for p in sorted(base.rglob("*")) if p.is_file()}
    assert read(c/"preservation-before.json")==read(RECOVERY/"preservation-before.json")
    prior = read(RECOVERY/"run-evidence-sha256.json") | read(RECOVERY/"previous-nvfp4-sha256.json")
    verify = read(RECOVERY/"verification.json")
    assert all(historical[k]==v for k,v in prior.items())
    assert file_hash(RECOVERY/"REPORT.md")==verify["report_sha256"]
    target=c/"historical-nvfp4-sha256.json"
    if finish:
        assert historical==read(target)
        write(c/"historical-integrity.json",{"passed":True,"preexisting_non_nvfp4_files":read(c/"preservation.json")["files"],
              "prior_nvfp4_files":len(historical),"failed_gate_sha256":file_hash(RECOVERY/"comparison/development-gate.json"),
              "historical_report_sha256":verify["report_sha256"],"retained_recovery_raw_files":verify["raw_file_hashes"]})
    else:
        assert not target.exists()
        write(target,historical)


def initialize(c):
    from nvfp4_recovery.campaign import seal
    assert not (c/"plan.json").exists() and not (c/"runs").exists()
    historic=RECOVERY/"comparison"
    old=checked(historic)
    failure=read(historic/"development-gate.json")
    assert not failure["passed"] and {k for k,v in failure["checks"].items() if not v}=={"on quality"}
    assert read(historic/"smoke/gate.json")["passed"]
    assert read(historic/"analysis/03-N1-on-recovery01/trace-evidence.json")["verified"]
    assert read(RECOVERY/"archive-verification.json")["passed"] and (c/"historical-nvfp4-sha256.json").is_file()
    lock=subprocess.check_output([sys.executable,"-m","pip","freeze","--all"],text=True).strip()+"\n"
    atomic(c/"packages.txt",lock.encode())
    assert file_hash(c/"packages.txt")==old["packages_sha256"]==file_hash(RECOVERY/"packages/after-freeze.txt")
    lib=read(RECOVERY/"packages/load-proof.json")
    assert file_hash(Path(lib["path"]))==lib["sha256"]
    from bench.server import gpu
    write(c/"preflight.json",{"time_utc":datetime.now(timezone.utc).isoformat(),"python":sys.executable,
          "vllm":md.version("vllm"),"torch":md.version("torch"),"cuda_runtime":md.version("nvidia-cuda-runtime"),
          "flashinfer_python":md.version("flashinfer-python"),"shim":md.version("flashinfer-jit-cache"),
          "provider":md.version("flashinfer-jit-cache-sm120f"),"gpu":gpu(),"sharing":"desktop-shared",
          "elf_path":lib["path"],"elf_sha256":lib["sha256"],"package_lock_sha256":file_hash(c/"packages.txt")})
    plan={k:old[k] for k in ("configs","pins","guardrail","warmup","seeds","packages_sha256","common_controls",
          "historical_Q1","primary_client_sha256","concurrency","backend_rule","sharing","timing","archived_encoder_audit")}
    plan["campaign"]=c.name
    plan["study"]="Independent unprofiled follow-up on the previously evaluated fixed set"
    plan["incumbent"]="historical Q1"
    plan["source"]=dict(old["source"])
    extras=["nvfp4_followup/campaign.py","nvfp4_followup/PROTOCOL.md","nvfp4/analysis.py","nvfp4/results.py",
            "bench/score.py","bench/upstream/docvqa.py","bench/analysis.py","bench/study.py","bench/replay.py",
            "bench/inputs.py","bench/server.py","prefill_graph/results.py"]
    for k in extras:
        plan["source"][k]=file_hash(ROOT/k)
    for name,sha in plan["source"].items():
        dst=c/"source"/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dst)
        assert file_hash(dst)==sha
    shutil.copyfile(ROOT/"nvfp4_followup/PROTOCOL.md",c/"PROTOCOL.md")
    plan["analysis_rules"]={"file":rel(c/"PROTOCOL.md"),"sha256":file_hash(c/"PROTOCOL.md"),
          "passes_per_process":5,"pairs":3,"quality_repeats_per_page_per_arm":15,"bootstrap_draws":2000,
          "bootstrap_seed":20261123,"bootstrap_cluster":"source_group","point_tolerance":1e-12,
          "pause_threshold_seconds":2.5,"primary_scope":"six fresh unprofiled evaluation runs only"}
    plan["historical_evidence"]={rel(p):file_hash(p) for p in (historic/"development-gate.json",historic/"plan.json",
            RECOVERY/"analysis/development-answers.csv",historic/"smoke/gate.json",RECOVERY/"packages/load-proof.json",
            historic/"analysis/03-N1-on-recovery01/trace-evidence.json",historic/"analysis/04-Q1-on-recovery01/trace-evidence.json")}
    plan["data_hashes"]={rel(p):file_hash(p) for p in (DATA/"eval_manifest.jsonl",DATA/"dev_manifest.jsonl",DATA/"input_metadata.jsonl")}
    pages=keyed(rows(DATA/"eval_manifest.jsonl"))
    meta=keyed(rows(DATA/"input_metadata.jsonl"))
    assert len(pages)==200 and len({x["source_group"] for x in pages.values()})==171
    assert set(pages).isdisjoint(plan["warmup"]["samples"])
    for key in pages:
        req=meta[key]["request_sha256"]
        assert file_hash(ART/"bodies"/(req+".json"))==req and file_hash(ROOT/pages[key]["image_path"])==pages[key]["image_sha256"]
    plan["instances"]={}
    for pair in ("1","2","3"):
        spec=old["instances"][pair]
        src=ROOT/spec["file"]
        assert file_hash(src)==spec["sha256"]
        items=rows(src)
        seq=[(r["page_id"],r["request_sha256"]) for r in items]
        assert len(items)==len({r["instance_id"] for r in items})==1000 and seq==seq[:200]*5 and {k for k,_ in seq[:200]}==set(pages)
        assert all(r["pass"]==i//200+1 and r["position"]==i%200+1 and meta[r["page_id"]]["request_sha256"]==r["request_sha256"]
                   for i,r in enumerate(items))
        dst=c/"instances"/src.name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
        plan["instances"][pair]={**spec,"file":rel(dst),"archived_file":spec["file"]}
    sequence=[j for j in old["jobs"] if j["pair"]]
    assert [j["arm"] for j in sequence]==["Q1","N1","N1","Q1","Q1","N1"] and not any(j["profile"] for j in sequence)
    plan["jobs"]=[{"id":f"{i:02d}-p{j['pair']}-{j['arm']}-{c.name.split('-')[-1]}","arm":j["arm"],"profile":False,"pair":j["pair"]}
                  for i,j in enumerate(sequence,1)]
    seal(c,plan)
    # The shared collector hashes this filename. Keep the historical failure literally intact.
    shutil.copyfile(historic/"development-gate.json",c/"development-gate.json")
    assert not read(c/"development-gate.json")["passed"]
    write(c/"freeze.json",{"passed":True,"scope":"Independent follow-up plan and environment integrity before first collection",
          "original_development_gate_passed":False,"historical_gate":rel(historic/"development-gate.json"),
          "gate_sha256":file_hash(c/"development-gate.json"),"plan_sha256":file_hash(c/"plan.json"),
          "protocol_sha256":file_hash(c/"PROTOCOL.md"),"frozen_utc":datetime.now(timezone.utc).isoformat(),
          "runs_at_freeze":0,"order":plan["jobs"],"page_orders":plan["instances"],"package_sha256":old["packages_sha256"]})


def validated(c):
    plan=checked(c)
    freeze=read(c/"freeze.json")
    assert freeze["passed"] and not freeze["original_development_gate_passed"]
    assert file_hash(RECOVERY/"comparison/development-gate.json")==freeze["gate_sha256"]==file_hash(c/"development-gate.json")
    assert not read(c/"development-gate.json")["passed"]
    assert file_hash(c/"PROTOCOL.md")==freeze["protocol_sha256"] and freeze["order"]==plan["jobs"]
    assert all(file_hash(ROOT/p)==h for p,h in (plan["data_hashes"]|plan["historical_evidence"]).items())
    return plan


def run(c, n):
    from nvfp4_recovery.validated import with_alias
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    plan=validated(c)
    assert 1<=n<=len(plan["jobs"])
    job=plan["jobs"][n-1]
    for prev in plan["jobs"][:n-1]:
        assert (c/"runs"/prev["id"]/"outcome.json").exists() or (c/"interruptions"/(prev["id"]+".json")).exists()
    assert not (c/"runs"/job["id"]).exists()
    with_alias(RECOVERY,c,job)


if __name__=="__main__":
    c=Path(sys.argv[1]).resolve()
    action=sys.argv[2]
    if action in ("baseline","verify-history"):
        archive(c,action=="verify-history")
    elif action=="init":
        initialize(c)
    elif action=="run":
        run(c,int(sys.argv[3]))
    else:
        raise ValueError(action)
