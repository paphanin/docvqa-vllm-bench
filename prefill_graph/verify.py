"""Final offline integrity checks for the fixed-set experiment."""
import argparse
import csv
import json
import re
import shutil
from pathlib import Path

from bench.files import ROOT, digest, encode, file_hash, read, rows, write
from .campaign import HERE, checked_plan


def iteration_sum(path):
    line=next(s for s in path.read_text().splitlines() if s.startswith("vllm:iteration_tokens_total_sum{"))
    return int(float(line.rsplit(" ",1)[1]))


def verify_campaign(campaign):
    plan=checked_plan(campaign)
    frozen=read(campaign/"freeze.json")
    assert frozen["passed"] and frozen["dev_evidence_sha256"]=={n:file_hash(campaign/n) for n in frozen["dev_evidence_sha256"]}
    outputs={}
    identities=set()
    pairs={}
    for j in plan["jobs"]:
        path=campaign/"runs"/j["id"]
        cfg=read(path/"resolved-config.json")
        env=read(path/"environment.json")
        startup,cleanup=read(path/"startup.json"),read(path/"cleanup.json")
        assert startup["process_group"]==cleanup["owned_process_group"] and env["sharing"]=="desktop-shared"
        assert cfg["instance_id"] not in identities and env["code"]["sha256"]==read(ROOT/"matched_profile/plan.json")["benchmark_source_sha256"]
        identities.add(cfg["instance_id"])
        reqs=rows(path/"measured/requests.jsonl")
        steps=rows(path/"dispatch.jsonl")
        reported=read(path/"summary.json")
        observed_tokens=iteration_sum(path/"metrics-after.txt")-iteration_sum(path/"metrics-before.txt")
        assert observed_tokens==sum(s["dispatch_tokens"] for s in steps)
        assert sum(s["prefill_tokens"] for s in steps)==reported["prompt_tokens"]
        assert len(reqs)==(20 if j["profile"] else 200)
        assert len(list((path/"measured/raw").glob("*.sse")))==len(reqs)
        assert len(list((path/"measured/raw").glob("*.txt")))==len(reqs)
        proto=read(path/"protocol.json")
        assert digest(encode([r["sample_id"] for r in reqs]))==j["order_sha256"]==proto["order_sha256"]
        arms=pairs.setdefault(j["pair"],{})
        arms[j["arm"]]=[(r["sample_id"],r["request_sha256"],r["image_sha256"]) for r in reqs]
        if j["profile"]:
            trace=read(path/"trace-verification.json")
            assert file_hash(ROOT/trace["trace"])==trace["clock"]["sha256"] and trace["scope_shape_matches"]==len(steps)
            assert trace["clock"]["encloses_all_client_lifetimes"]
        else:
            assert proto["confirmation_seal"]==file_hash(campaign/"freeze.json")
            assert not (path/"traces").exists() and cfg["profiler_config"]["profiler"] is None
        data=(path/"server.log").read_bytes()
        section=read(path/"measured-log-window.json")
        notices=[s[:450] for s in data[section["start_byte"]:section["end_byte"]].decode(errors="replace").splitlines()
                 if re.search(r"starting torch\.compile|recompil|capturing cuda graphs|autotun|out of memory|preempt",s,re.I)]
        outputs[j["id"]]={"profile":j["profile"],"pages":len(reqs),"step_count":len(steps),
            "scheduled_tokens_native_metrics_delta":observed_tokens,"measured_log_notices":notices,
            "cleanup_exit_code":cleanup["exit_code"],"gpu_before":env["gpu_before"]}
    assert len(identities)==8 and len(pairs)==4 and all(a["Q1"]==a["P1"] for a in pairs.values())
    assert sum(v["pages"] for v in outputs.values())==1240
    for n in range(4):
        a=read(campaign/("config-diff.json" if n==0 else f"pair-{n}-config-audit.json"))
        assert a["passed"] and not a["unexplained_fields"]
    assert read(campaign/"preservation.json")["passed"]
    with (campaign/"per-run.csv").open() as stream:
        reported=list(csv.DictReader(stream))
    assert len(reported)==6
    for row in reported:
        s=read(campaign/"runs"/row["run"]/"summary.json")
        assert all(float(row[k])==s[k] for k in ("completed_per_s","p50_ready_s","p95_ready_s","p50_first_s","p95_first_s",
                                                 "outcome_anls","outcome_em","failures","truncations","output_tokens"))
    source=campaign/"source"
    source.mkdir(exist_ok=True)
    for code in sorted(HERE.glob("*.py")):
        target=source/code.name
        if target.exists():
            assert file_hash(target)==file_hash(code)
        else:
            shutil.copyfile(code,target)
    stored={f.relative_to(campaign).as_posix():file_hash(f) for f in sorted((campaign/"runs").rglob("*")) if f.is_file()}
    write(campaign/"run-evidence-sha256.json",stored)
    write(campaign/"verification.json",{"passed":True,"fresh_instances":len(identities),
          "identical_request_order_body_image_each_pair":True,"raw_measured_outputs":1240,
          "unprofiled_evaluation_outputs":1200,"development_profiled_outputs":40,"individual_run_files":len(stored),
          "run_file_inventory_sha256":file_hash(campaign/"run-evidence-sha256.json"),"runs":outputs,
          "source_sha256":{f.name:file_hash(f) for f in source.glob("*.py")},
          "protected_archive":read(campaign/"preservation.json")["before_sha256"]})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("campaign",type=Path)
    verify_campaign(parser.parse_args().campaign.resolve())
