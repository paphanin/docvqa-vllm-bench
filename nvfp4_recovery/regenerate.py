"""Recompute saved development analyses into a temporary directory using only retained evidence."""
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from bench.files import file_hash, read, rel, rows, write
from nvfp4 import results
from nvfp4.analysis import inspect, trace
from nvfp4.plan import checked


def regenerate(c):
    d=c/"comparison"
    plan=checked(d)
    with tempfile.TemporaryDirectory(prefix="docvqa-recovery-") as scratch:
        tmp=Path(scratch)
        mappings={read(d/k)["original"]:read(d/k)["measured_attempt"] for k in
                  ("startup-recovery.json","candidate-startup-recovery.json") if (d/k).is_file()}
        def replay_observation(output,plan,job):
            path=d/"runs"/mappings.get(job["id"],job["id"])
            return inspect(output,plan,job,path),path
        with patch.object(results,"observed",replay_observation):
            _,outcome=results.development(tmp,plan)
        assert outcome==read(d/"development-gate.json")
        smoke_plan=checked(d/"smoke")
        raw=d/"smoke/runs"/smoke_plan["jobs"][0]["id"]
        destination=tmp/"smoke/analysis"
        destination.mkdir(parents=True)
        trace(raw,destination,rows(raw/"measured/requests.jsonl"),"N1")
        comparisons={}
        for file in sorted(tmp.rglob("*")):
            if not file.is_file():
                continue
            existing=d/file.relative_to(tmp)
            actual=file_hash(file)
            comparisons[rel(existing)]={"sha256":actual,"matches_saved_bytes":actual==file_hash(existing)}
        passed=all(r["matches_saved_bytes"] for r in comparisons.values())
        write(c/"regeneration.json",{"passed":passed,"compared":len(comparisons),"files":comparisons,
             "method":"Fresh offline reconstruction in a temporary directory from four complete runs and the one-page smoke. The scorer, retained SSE parser, worker and trace correlation code regenerated the measurements and development gate."})
        if not passed:
            raise RuntimeError("Inspect regeneration.json")


if __name__=="__main__":
    regenerate(Path(sys.argv[1]).resolve())
