"""Check that two offline passes over the retained six runs give identical derived evidence."""
import sys
from pathlib import Path

from bench.files import file_hash, rel, write
from .analysis import analyze
from .review import apply


def derived(d):
    files=[p for p in (d/"analysis").rglob("*") if p.is_file() and p.name!="review-labels.json"]
    files.extend(d.glob("resolved-pair-*-diff.json"))
    return {rel(p):file_hash(p) for p in sorted(files)}


if __name__=="__main__":
    c=Path(sys.argv[1]).resolve()
    d=c/"fixed200"
    before=derived(d)
    assert (d/"analysis/changed-answers-reviewed.csv").exists()
    analyze(d)
    apply(d)
    after=derived(d)
    differences=sorted(k for k in before.keys()|after.keys() if before.get(k)!=after.get(k))
    write(c/"regeneration.json",{"matched":not differences,"compared":len(after),"differences":differences,
          "sha256":after,"manual_review_sha256":file_hash(d/"analysis/review-labels.json"),
          "method":"Two offline derivations from the same retained six raw runs. The original scorer, wire/clock checks, bootstrap, and the review using the recorded labels were rerun. No server was launched."})
    assert not differences,differences
