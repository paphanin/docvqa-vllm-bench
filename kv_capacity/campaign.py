"""Plan, run and verify the two-budget C=8 comparison in its own directory."""
import argparse
import copy
import importlib.metadata as md
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from bench.files import ART, DATA, ROOT, atomic, file_hash, keyed, read, rel, rows, write
from nvfp4.plan import checked

PRIOR = ART / "nvfp4/20261125T103125Z-followup01/fixed200"
DEV = ART / "nvfp4/20261125T094600Z-recovery01/comparison"
BUDGETS = {"K0": 768 << 20, "K1": 1536 << 20}
RULES = ROOT / "CODEX_HANDOFF_KV_CAPACITY.md"

def now():
    return datetime.now(timezone.utc).isoformat()

def copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)

def history(c, finish):
    prior = PRIOR.parent
    original = read(prior / "preservation-before.json") | read(prior / "historical-nvfp4-sha256.json")
    stored = c / "historical-sha256.json"
    if not finish:
        assert not stored.exists()
        for p in prior.rglob("*"):
            if p.is_file():
                original[rel(p)] = file_hash(p)
        write(stored, original)
    before = read(stored)
    assert before.items() >= original.items()
    mismatches = [k for k,h in before.items() if not (ROOT/k).is_file() or file_hash(ROOT/k) != h]
    write(c/("historical-integrity.json" if finish else "historical-baseline.json"),
          {"at": now(), "verified": not mismatches, "historical_files": len(before), "differences": mismatches,
           "manifest_sha256": file_hash(stored)})
    assert not mismatches, mismatches

def preflight(c):
    from bench.server import gpu
    assert not (c/"plan.json").exists()
    c.mkdir(parents=True,exist_ok=True)
    lock = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True).strip()+"\n"
    atomic(c/"packages.txt", lock.encode())
    assert file_hash(c/"packages.txt") == file_hash(PRIOR/"packages.txt")
    packages = {k: md.version(k) for k in ("vllm","torch","flashinfer-python","flashinfer-jit-cache","flashinfer-jit-cache-sm120f")}
    comp = Path(md.distribution("vllm").locate_file("vllm/config/compilation.py"))
    fields = [f"{i}: {s}" for i,s in enumerate(comp.read_text().splitlines(),1)
              if any(k in s for k in ("decode_cudagraph_capture_request_sizes","prefill_cudagraph_capture_token_sizes","max_cudagraph_capture_size"))]
    assert fields
    atomic(c/"installed-capture-fields.txt", ("\n".join(fields)+"\n").encode())
    state = subprocess.run(["systemctl","show","init.scope","-p","ActiveState","-p","SubState","-p","Result","-p","TimeoutStopUSec"],capture_output=True,text=True)
    write(c/"preflight.json", {"utc":now(),"gpu":gpu(),"desktop_shared":True,"python":sys.executable,"packages":packages,
          "package_sha256":file_hash(c/"packages.txt"),"capture_source":str(comp),"capture_source_sha256":file_hash(comp),
          "init_scope_observation":state.stdout,"init_scope_query_exit":state.returncode})
    assert packages["vllm"]=="0.34.0" and packages["torch"].startswith("2.14.0")

def init(c):
    assert not (c/"plan.json").exists() and not (c/"runs").exists()
    old = read(PRIOR/"plan.json")
    assert file_hash(PRIOR/"plan.json")==read(PRIOR/"plan-seal.json")["sha256"]
    assert read(c/"historical-baseline.json")["verified"]
    assert read(c/"preflight.json")["package_sha256"] == old["packages_sha256"]
    original = old["configs"]["Q1"]
    record = PRIOR/"runs/01-p1-Q1-200pg"
    launch = read(record/"launch.json")
    assert launch["revision"]==old["pins"]["Q1"]["revision"] and launch["config"]["compile"]==original["compile"]
    configs={}
    for arm,budget in BUDGETS.items():
        cfg=copy.deepcopy(original)
        cfg["condition"]=arm
        cfg["workload"].update(max_num_seqs=8, kv_cache_memory_bytes=budget,
                               kv_derivation="Prespecified shared BF16 GPU KV budget at eight clients")
        for comp in (cfg["compile"],cfg["runtime"]["compilation"]):
            assert comp["cudagraph_mode"]=="FULL_AND_PIECEWISE" and comp["prefill_cudagraph_capture_token_sizes"]==[1,2,4,8]
            assert not any(k in comp for k in ("cudagraph_capture_sizes","max_cudagraph_capture_size"))
            comp["decode_cudagraph_capture_request_sizes"]=list(range(1,9))
        configs[arm]=cfg
    comparison=copy.deepcopy(configs["K1"])
    comparison["condition"]="K0"
    comparison["workload"]["kv_cache_memory_bytes"]=BUDGETS["K0"]
    assert comparison==configs["K0"]
    write(c/"requested-diff.json", {"archived_launch":rel(record/"launch.json"),"checkpoint_path":launch["argv"][2],
          "served_alias":original["contract"]["alias"],"common_changes_from_C4":{"client_slots":[4,8],"max_num_seqs":[4,8],
          "decode_cudagraph_capture_request_sizes":[original["compile"]["decode_cudagraph_capture_request_sizes"],list(range(1,9))]},
          "K1_minus_K0_serving_fields":{"kv_cache_memory_bytes":list(BUDGETS.values())},"all_other_serving_fields_equal":True})
    pages=keyed(rows(DATA/"dev_manifest.jsonl")+rows(DATA/"eval_manifest.jsonl"))
    meta=keyed(rows(DATA/"input_metadata.jsonl"))
    assert len(pages)==220
    for k,r in pages.items():
        image=ROOT/r["image_path"]
        with image.open("rb") as handle:
            assert handle.read(3)==b"\xff\xd8\xff" and r["mime"]=="image/jpeg"
        assert file_hash(image)==r["image_sha256"]==meta[k]["image_sha256"]
        sha=meta[k]["request_sha256"]
        assert file_hash(ART/"bodies"/(sha+".json"))==sha
    instances={}
    for pair in range(4):
        spec=(read(DEV/"plan.json") if pair==0 else old)["instances"][str(pair)]
        src=ROOT/spec["file"]
        dest=c/"instances"/src.name
        assert file_hash(src)==spec["sha256"]
        copy_file(src,dest)
        items=rows(dest)
        assert len(items)==len({x["page_id"] for x in items})==(200 if pair else 20)
        assert {x["page_id"] for x in items}==set(keyed(rows(DATA/("eval_manifest.jsonl" if pair else "dev_manifest.jsonl"))))
        assert all(x["pass"]==1 and x["position"]==i and x["request_sha256"]==meta[x["page_id"]]["request_sha256"] for i,x in enumerate(items,1))
        assert not pair or len({x["source_group"] for x in items})==171
        instances[str(pair)]={"file":rel(dest),"source":rel(src),"sha256":file_hash(dest),"count":len(items),
                              "scheduled_prompt_tokens":sum(x["expected_prompt_tokens"] for x in items)}
    warm=[k for k in old["warmup"]["samples"] for _ in range(2)]
    assert set(warm).isdisjoint(keyed(rows(DATA/"eval_manifest.jsonl")))
    jobs=[{"id":f"{i:02d}-{'p'+str(rep) if rep else 'dev'}-{arm}","arm":arm,"pair":rep,"profile":False}
          for i,(rep,arm) in enumerate(((0,"K0"),(0,"K1"),(1,"K0"),(1,"K1"),(2,"K1"),(2,"K0"),(3,"K0"),(3,"K1")),1)]
    source={k:file_hash(ROOT/k) for k in ("kv_capacity/runner.py","bench/replay.py","bench/server.py","nvfp4/telemetry.py","nvfp4/worker.py",
          "bench/worker.py","prefill_graph/observer.py","nvfp4/collect.py","bench/inputs.py","bench/score.py","bench/analysis.py","bench/upstream/docvqa.py")}
    for name in source:
        copy_file(ROOT/name,c/"source"/name)
    copy_file(RULES,c/"HANDOFF.md")
    copy_file(PRIOR/"runtime/setup/serve-help.txt",c/"runtime/setup/serve-help.txt")
    plan={"campaign":c.name,"archived_launch":rel(record/"launch.json"),"historical_controls":read(record/"controls.json"),
          "archived_checkpoint":launch["argv"][2],"configs":configs,"concurrency":8,"pins":{arm:old["pins"]["Q1"] for arm in BUDGETS},
          "warmup":{"samples":warm,"concurrencies":[1,4,8],"passes_per_concurrency":1},"instances":instances,"guardrail":old["guardrail"],
          "jobs":jobs,"seeds":old["seeds"],"packages_sha256":old["packages_sha256"],"source":source,"primary_client_sha256":source["bench/replay.py"],
          "handoff_sha256":file_hash(c/"HANDOFF.md"),"data_hashes":old["data_hashes"],"analysis_rules":{"quality":"Original scorer; mean three outcomes within each page, equal page weights, paired source-document bootstrap, 171 documents, 2000 draws",
          "bootstrap_seed":20261123,"point_tolerance":1e-12,"latency_target":None,"latency":"absolute and paired p50/p95; report throughput-latency tradeoff",
          "rate":"completed over first submission through last terminal including pauses and drain; paired rate ratios and geometric mean",
          "gauge_interval_seconds":0.25,"pause_seconds":2.5,"client_slots":8,"quality_gate_stage":"primary only","execution":"unprofiled, one pass per process"},
          "sharing":"desktop-shared RTX 5090","utc":now()}
    assert all(file_hash(ROOT/k)==v for k,v in plan["data_hashes"].items())
    write(c/"plan.json",plan)
    write(c/"plan-seal.json",{"sha256":file_hash(c/"plan.json"),"utc":now(),"runs_at_seal":0})
    write_commands(c)

def freeze(c):
    plan=checked(c)
    gate=c/"analysis/development-gate.json"
    assert read(gate)["passed"] and not (c/"freeze.json").exists()
    assert {p.name for p in (c/"runs").iterdir()} == {j["id"] for j in plan["jobs"][:2]}
    write(c/"freeze.json",{"passed":True,"utc":now(),"primary_runs_at_freeze":0,"plan_sha256":file_hash(c/"plan.json"),
          "development_gate_sha256":file_hash(gate),"orders":plan["instances"],"primary_jobs":plan["jobs"][2:],
          "source_sha256":{p.name:file_hash(p) for p in (ROOT/"kv_capacity").glob("*.py")}})

def run(c,n):
    from .runner import run as collect
    plan=checked(c)
    assert 1<=n<=8 and all(file_hash(ROOT/v["file"])==v["sha256"] for v in plan["instances"].values())
    assert all(file_hash(ROOT/k)==v for k,v in plan["data_hashes"].items())
    if n>2:
        assert read(c/"freeze.json")["plan_sha256"]==file_hash(c/"plan.json")
        assert read(c/"freeze.json")["development_gate_sha256"]==file_hash(c/"analysis/development-gate.json")
    for j in plan["jobs"][:n-1]:
        assert read(c/"runs"/j["id"]/"outcome.json")["state"]=="measured"
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    collect(c, plan, plan["jobs"][n-1])

def write_commands(c):
    # Each job is a separate foreground WSL process; the host launcher preserves its exit and log.
    command=f"python -m kv_capacity.host"
    body=f"""# Reproduction commands

From PowerShell in the checkout, run the following command for a new campaign. The command chooses a new UTC-stamped directory, performs the preflight, freezes the inputs and runs the two development processes. A passing development integrity check releases the six prespecified primary processes. Each process runs one pass. The host retains every attempt and stops on an interruption.

```powershell
{command} new
```

To regenerate the numeric reports and talk figure for this completed campaign offline, run the following command from the same checkout.

```powershell
{command} report {rel(c)}
```

To print these commands again, use `python -m kv_capacity.campaign {rel(c)} commands`. The plan and session files give each original job ordinal and its host command.
"""
    atomic(c/"COMMANDS.md",body.encode())
    print(body)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("action",choices=["baseline","preflight","init","freeze","run","verify-history","commands"])
    parser.add_argument("ordinal",nargs="?",type=int)
    args=parser.parse_args()
    c=args.directory.resolve()
    if c.parent!=(ART/"kv-capacity") or c.name in ("",".",".."):
        parser.error("expected a campaign directory under artifacts/kv-capacity")
    if args.action in ("baseline","verify-history"):
        history(c, args.action=="verify-history")
    elif args.action=="run":
        run(c,args.ordinal)
    else:
        {"preflight":preflight,"init":init,"freeze":freeze,"commands":write_commands}[args.action](c)

if __name__=="__main__":
    main()
