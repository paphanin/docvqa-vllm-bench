"""Join descriptive labels to verbatim answer differences without touching primary scores."""
import sys
from pathlib import Path

from bench.files import read, rows, write
from .analysis import ARMS, csv_file

CATEGORIES = {"formatting only","equivalent wording","changed content","uncertain","terminal outcome"}


def apply(d):
    out=d/"analysis"
    comparisons=rows(out/"changed-answer-combinations.jsonl")
    labels=read(out/"review-labels.json")
    assert set(labels)=={r["id"] for r in comparisons}
    primary=read(out/"quality.json")
    denominator=primary["unique_pages"]*primary["observations_per_page_per_arm"]
    categories={}
    detailed=[]
    for r in comparisons:
        category,why=labels[r["id"]]
        assert category in CATEGORIES and why
        if r["Q1_status"]!=r["N1_status"]:
            assert category=="terminal outcome"
        n=len(r["instances"])
        assert n==sum(r["counts_by_pair"])
        delta_a=r["N1_outcome_anls"]-r["Q1_outcome_anls"]
        delta_e=r["N1_outcome_em"]-r["Q1_outcome_em"]
        group=categories.setdefault(category,{"instances":0,"combinations":0,"page_ids":set(),
                   "EM_wins":0,"EM_losses":0,"ANLS_change_sum":0.0,"EM_change_sum":0.0,"counts_by_pair":[0,0,0]})
        group["instances"]+=n
        group["combinations"]+=1
        group["page_ids"].add(r["page"])
        group["EM_wins"]+=n*(delta_e>0)
        group["EM_losses"]+=n*(delta_e<0)
        group["ANLS_change_sum"]+=n*delta_a
        group["EM_change_sum"]+=n*delta_e
        for i,value in enumerate(r["counts_by_pair"]):
            group["counts_by_pair"][i]+=value
        detailed.append({"id":r["id"],"page":r["page"],"document":r["document"],"category":category,"rationale":why,
              "matched_instances":n,"pair1":r["counts_by_pair"][0],"pair2":r["counts_by_pair"][1],"pair3":r["counts_by_pair"][2],
              "question":r["question"],"Q1_raw":r["Q1_raw"],"N1_raw":r["N1_raw"],"Q1_status":r["Q1_status"],"N1_status":r["N1_status"],
              "Q1_ANLS":r["Q1_outcome_anls"],"N1_ANLS":r["N1_outcome_anls"],"Q1_EM":r["Q1_outcome_em"],"N1_EM":r["N1_outcome_em"],
              "references":str(r["references"]),"instances":" | ".join(r["instances"])})
    for g in categories.values():
        g["page_ids"]=sorted(g["page_ids"])
        g["pages"]=len(g["page_ids"])
        g["contribution_to_pooled_ANLS_delta"]=g["ANLS_change_sum"]/denominator
        g["contribution_to_pooled_EM_delta"]=g["EM_change_sum"]/denominator
    for m,key in (("ANLS","mean_delta_anls"),("EM","mean_delta_em")):
        assert abs(sum(g["contribution_to_pooled_"+m+"_delta"] for g in categories.values())-primary[key])<1e-12
    columns=(list(detailed[0]) if detailed else ["id","page","document","category","rationale","matched_instances","pair1","pair2","pair3","question","Q1_raw","N1_raw","Q1_status","N1_status","Q1_ANLS","N1_ANLS","Q1_EM","N1_EM","references","instances"])
    csv_file(out/"changed-answers-reviewed.csv",detailed,columns)
    pg=rows(out/"page-outcomes.jsonl")
    var={a:[r["page"] for r in pg if len(r[a])>1] for a in ARMS}
    write(out/"answer-review.json",{"matched_instances":denominator,"identical_raw_and_status":denominator-sum(len(r["instances"]) for r in comparisons),
        "changed_instances":sum(len(r["instances"]) for r in comparisons),"unique_combinations":len(comparisons),
        "changed_pages":sorted({r["page"] for r in comparisons}),"categories":categories,"within_arm_variable_pages":var,
        "primary_scoring_adjustments":0,"point_deltas_reconciled_from_original_scores":True})


if __name__=="__main__":
    apply(Path(sys.argv[1]).resolve())
