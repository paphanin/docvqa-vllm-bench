"""Regenerate the fixed-set estimates, aligned answer changes, and pause evidence from raw runs."""
import csv
import json
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from statistics import geometric_mean, mean

import numpy as np

from bench.files import DATA, ROOT, digest, encode, jsonl, keyed, read, rel, rows, write
from bench.analysis import paired_scores
from bench.study import gate
from nvfp4.results import config_diff, observed
from nvfp4_recovery.export import tuning
from .campaign import validated

METRICS = ("outcome_anls","outcome_em","text_anls","text_em")
ARMS = ("Q1","N1")


def csv_file(path, data, fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields or list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def cluster_intervals(groups, samples):
    # Match bench.analysis.paired_scores: sorted page IDs determine the order of the groups.
    sums=np.array([samples[indices].sum(axis=0) for indices in groups])
    counts=np.array([len(indices) for indices in groups])
    rng=np.random.default_rng(20261123)
    draw=rng.integers(0,len(groups),(2000,len(groups)))
    arm_values=sums[draw].sum(axis=1)/counts[draw].sum(axis=1)[:,None,None]
    arm_ci=np.percentile(arm_values,[2.5,97.5],axis=0)
    delta=arm_values[:,1]-arm_values[:,0]
    delta_ci=np.percentile(delta,[2.5,97.5],axis=0)
    point=samples.mean(axis=0)
    return {m:{a:{"mean":float(point[ai,j]),"ci95":arm_ci[:,ai,j].tolist()} for ai,a in enumerate(ARMS)}|
              {"N1_minus_Q1":{"mean":float(point[1,j]-point[0,j]),"ci95":delta_ci[:,j].tolist()}}
            for j,m in enumerate(METRICS)}


def review_inputs(c, plan, result):
    out=c/"analysis"
    pages=keyed(rows(DATA/"eval_manifest.jsonl"))
    keys=sorted(pages)
    position={k:i for i,k in enumerate(keys)}
    clusters=defaultdict(list)
    for i,k in enumerate(keys):
        clusters[pages[k]["source_group"]].append(i)
    passes=plan["analysis_rules"]["passes_per_process"]
    repeats=3*passes
    all_scores=np.full((3,passes,len(keys),2,len(METRICS)),np.nan)
    changes={}
    variants={a:defaultdict(Counter) for a in ARMS}
    for pair in (1,2,3):
        runs={j["arm"]:c/"runs"/j["id"] for j in plan["jobs"] if j["pair"]==pair}
        records=[rows(runs[a]/"measured/requests.jsonl") for a in ARMS]
        scores=[keyed(rows(runs[a]/"scores.jsonl")) for a in ARMS]
        for q,n in zip(*records,strict=True):
            sid=q["sample_id"]
            assert sid==n["sample_id"] and q["request_sha256"]==n["request_sha256"] and q["page_id"]==n["page_id"]
            k=q["page_id"]
            statuses=(q["status"],n["status"])
            raw=tuple((ROOT/r["raw_text_path"]).read_bytes().decode() for r in (q,n))
            for ai,(arm,r,s) in enumerate(zip(ARMS,(q,n),scores,strict=True)):
                assert s[sid]["status"]==r["status"] and s[sid]["answer"]==r["answer"]
                variants[arm][k][raw[ai],r["status"]]+=1
                all_scores[pair-1,r["pass"]-1,position[k],ai,:]=[s[sid][m] for m in METRICS]
            if raw[0]==raw[1] and statuses[0]==statuses[1]:
                continue
            identity=digest(encode([k,raw,statuses]))[:16]
            if identity not in changes:
                changes[identity]={"id":identity,"page":k,"document":pages[k]["source_group"],"question":pages[k]["question"],
                  "references":pages[k]["answers"],"Q1_raw":raw[0],"N1_raw":raw[1],"Q1_status":statuses[0],"N1_status":statuses[1],
                  **{f"{a}_{m}":s[sid][m] for a,s in zip(ARMS,scores,strict=True) for m in METRICS},
                  "instances":[],"counts_by_pair":[0,0,0]}
            entry=changes[identity]
            assert (entry["page"],entry["Q1_raw"],entry["N1_raw"])==(k,*raw)
            entry["instances"].append(sid)
            entry["counts_by_pair"][pair-1]+=1
    assert np.isfinite(all_scores).all() and len(clusters)==171
    pooled=all_scores.mean(axis=(0,1))
    stats={"pooled":cluster_intervals(list(clusters.values()),pooled)}
    for i,per_pair in enumerate(all_scores,1):
        stats[f"pair_{i}"]=cluster_intervals(list(clusters.values()),per_pair.mean(axis=0))
    for metric,short in (("outcome_anls","anls"),("outcome_em","em")):
        computed=stats["pooled"][metric]["N1_minus_Q1"]
        np.testing.assert_allclose(computed["mean"],result["quality"]["mean_delta_"+short],rtol=0,atol=1e-12)
        np.testing.assert_allclose(computed["ci95"],result["quality"][short+"_ci95"],rtol=0,atol=1e-12)
    write(out/"document-bootstrap.json",{"unique_pages":len(keys),"documents":len(clusters),"point_weight":"equal weight per page",
         "resample":"2,000 document-cluster draws with replacement; both arms and all pages in each cluster retained",
         "seed":20261123,"repetitions_per_arm_per_page":repeats,"metrics":stats})
    order=sorted(changes.values(),key=lambda r:(r["page"],r["Q1_raw"],r["N1_raw"],r["id"]))
    jsonl(out/"changed-answer-combinations.jsonl",order)
    page_records=[]
    for i,k in enumerate(keys):
        row={"page":k,"document":pages[k]["source_group"],"question":pages[k]["question"],"references":pages[k]["answers"]}
        for ai,a in enumerate(ARMS):
            row[a]=[{"raw":text,"status":state,"count":count} for (text,state),count in sorted(variants[a][k].items())]
            assert sum(x["count"] for x in row[a])==repeats
            row.update({f"{a}_{m}":float(pooled[i,ai,j]) for j,m in enumerate(METRICS)})
        page_records.append(row)
    jsonl(out/"page-outcomes.jsonl",page_records)
    return order,page_records


def timeline(c, r, pair_paths):
    path=c/"runs"/r["directory"]
    records=rows(path/"measured/requests.jsonl")
    score_path=c/"analysis"/path.name/"pause-audit.json"
    audited=read(score_path)
    other=rows(pair_paths["N1" if r["job"]["arm"]=="Q1" else "Q1"]/"measured/requests.jsonl")
    partners=keyed(other)
    terminal=lambda rec:rec["t_ready"] or rec["t_failure"]
    first=min(x["t_submit"] for x in records)
    events=sorted([(x["t_submit"],1,x["sample_id"]) for x in records]+[(terminal(x),-1,x["sample_id"]) for x in records])
    active=set()
    vacancies=deque()
    refills=[]
    submitted=0
    for t,op,key in events:
        if op==-1:
            active.remove(key)
            if submitted<len(records):
                vacancies.append((t,key))
        else:
            if vacancies:
                release,prior=vacancies.popleft()
                refills.append((t-release,prior,key,release,t))
            submitted+=1
            active.add(key)
        assert 0<=len(active)<=4
    sequence=sorted(records,key=terminal)
    gaps=[(terminal(b)-terminal(a),a["sample_id"],b["sample_id"]) for a,b in zip(sequence,sequence[1:])]
    max_gap,from_id,to_id=max(gaps)
    max_refill,release_id,new_id,lo,hi=max(refills)
    flagged=[]
    for span in audited["pauses"]:
        begin,end=span["start_ns"],span["end_ns"]
        affected=[x["sample_id"] for x in span["requests"]]
        sources=span["bracket_overlapping_gpu_samples"]
        info={}
        for col in ("utilization.gpu [%]","power.draw [W]","clocks.current.sm [MHz]","temperature.gpu [C]","memory.used [MiB]"):
            values=[float(s[col]) for s in sources if s["query_status"]=="ok" and s.get(col) not in (None,"unknown")]
            info[col]=[min(values),max(values)] if values else None
        flagged.append({"seconds":span["seconds"],"start_relative_s":(begin-first)/1e9,"end_relative_s":(end-first)/1e9,
                        "request_ids":affected,"submits_in_open_span":sum(begin<x["t_submit"]<end for x in records),
                        "first_content_in_open_span":sum(begin<(x["t_first_content"] or 0)<end for x in records),
                        "partner_ready_or_failure_ms":{k:(terminal(partners[k])-partners[k]["t_submit"])/1e6 for k in affected},
                        "overlapping_queries":len(sources),"query_ranges":info,"recorded_server_stage_means":r["stage_means"],
                        "scope":"Bracketing telemetry is whole device. Stage histogram means cover the complete run."})
    return {"run":path.name,"arm":r["job"]["arm"],"pair":r["job"]["pair"],"full_gap_s":r["longest_full_gap_s"],
        "pause_count":r["pause_count"],"largest_gap_between_terminals_s":max_gap/1e9,"gap_from":from_id,"gap_to":to_id,
        "largest_observable_vacancy_to_refill_ms":max_refill/1e6,"refill_release":release_id,"refill_submit":new_id,
        "refill_interval_relative_s":[(lo-first)/1e9,(hi-first)/1e9],"first_submit_to_first_terminal_s":(terminal(sequence[0])-first)/1e9,
        "observed_first_to_last_terminal_s":(terminal(sequence[-1])-terminal(sequence[0]))/1e9,"flags":flagged,
        "raw_pause_audit":rel(score_path)}


def analyze(c):
    plan=validated(c)
    results=[]
    repeats={a:[] for a in ARMS}
    ratios=[]
    all_paths={}
    for job in plan["jobs"]:
        r,path=observed(c,plan,job)
        assert all(r["checks"].values()) and not job["profile"]
        results.append(r)
        all_paths[job["pair"],job["arm"]]=path
        scores=rows(path/"scores.jsonl")
        for p in range(1,plan["analysis_rules"]["passes_per_process"]+1):
            group=[{**s,"sample_id":s["page_id"]} for s in scores if s["pass_index"]==p]
            assert len(group)==len({s["page_id"] for s in group})==200
            repeats[job["arm"]].append(group)
    pooled={}
    for a in ARMS:
        maps=[keyed(g) for g in repeats[a]]
        pooled[a]={m:mean(mean(g[k][m] for g in maps) for k in sorted(maps[0])) for m in METRICS}
        pooled[a].update({k:sum(r["summary"][k] for r in results if r["job"]["arm"]==a) for k in ("failures","truncations")})
    paired,ci=paired_scores(repeats["Q1"],repeats["N1"])
    quality={**ci,"pooled":pooled,"passed":gate(pooled["Q1"],pooled["N1"],plan["guardrail"]),"guardrail":plan["guardrail"],
             "observations_per_page_per_arm":len(repeats["Q1"])}
    jsonl(c/"analysis/paired-pages.jsonl",paired)
    write(c/"analysis/quality.json",quality)
    for p in (1,2,3):
        q,n=(all_paths[p,a] for a in ARMS)
        assert config_diff(c,f"pair-{p}",q,n)
        ratios.append(read(n/"summary.json")["completed_per_s"]/read(q/"summary.json")["completed_per_s"])
    compare={"quality":quality,"pairs":[{"pair":p,"ratio":ratio} for p,ratio in enumerate(ratios,1)],"geometric_mean":geometric_mean(ratios)}
    write(c/"analysis/comparison.json",compare)
    by_pair=defaultdict(dict)
    for r in results:
        by_pair[r["job"]["pair"]][r["job"]["arm"]]=r
    changes,pg=review_inputs(c,plan,compare)
    per_run=[]
    pauses=[]
    pairs=[]
    for p,both in sorted(by_pair.items()):
        paths={a:c/"runs"/r["directory"] for a,r in both.items()}
        for a,r in both.items():
            s,g=r["summary"],r["graph"]["all"]
            job=r["job"]
            ix=[j["id"] for j in plan["jobs"]].index(job["id"])+1
            details=tuning(paths[a])
            per_run.append({"position":ix,"pair":p,"arm":a,"run":r["directory"],**{k:v for k,v in s.items() if not isinstance(v,list)},
                **r["resources"],"autotune_span_s":details["startup_autotuner_span_s"],"actual_images":r["images"]["executed_image_items"],
                "pause_count":r["pause_count"],"longest_four_busy_no_terminal_s":r["longest_full_gap_s"],"steady":r["steady"],
                "measured_log_notices":json.dumps(r["measured_notices"]),"dispatch_steps":g["steps"],"replayed_steps":g["replayed_steps"],
                "padding_tokens":g["padding_tokens"],"telemetry_samples":r["sample_count"],"serving_samples":r["serving_samples"],
                "telemetry_query_errors":r["query_errors"],"inspection":rel(c/"analysis"/r["directory"]/"inspection.json")})
            pauses.append(timeline(c,r,paths))
        q,n=(both[a]["summary"] for a in ARMS)
        pair=compare["pairs"][p-1]
        row={"pair":p,"order":" then ".join(j["arm"] for j in plan["jobs"] if j["pair"]==p),"N1_over_Q1_rate":pair["ratio"]}
        for field in ("completed_per_s","makespan_s","p50_ready_s","p95_ready_s","p50_first_s","p95_first_s","p50_http_s","p95_http_s",*METRICS,
                      "expected","attempted","completed","failures","truncations","prompt_tokens","output_tokens"):
            row.update({f"Q1_{field}":q[field],f"N1_{field}":n[field],f"N1_minus_Q1_{field}":n[field]-q[field]})
        pairs.append(row)
    per_run.sort(key=lambda r:r["position"])
    assert len(set(r["instance_id"] for r in results))==6
    csv_file(c/"analysis/per-run.csv",per_run)
    csv_file(c/"analysis/all-paired-measures.csv",pairs)
    write(c/"analysis/timelines.json",pauses)
    flags=[s for r in pauses for s in r["flags"]]
    write(c/"analysis/accounting.json",{"positions":[r["run"] for r in per_run],"fresh_engine_instances":[r["instance_id"] for r in results],
         "unique_pages":len(pg),"documents":compare["quality"]["groups"],"measured":sum(r["attempted"] for r in per_run),
         "raw_changed_pairs":sum(len(x["instances"]) for x in changes),"distinct_changed_answer_combinations":len(changes),
         "pages_with_raw_between_arm_changes":len({x["page"] for x in changes}),
         "within_arm_variable_pages":{a:sum(len(row[a])>1 for row in pg) for a in ARMS},"flagged_pauses":len(flags),
         "all_run_checks":all(all(r["checks"].values()) for r in results),"warmed_every_run":all(r["steady"] for r in results),
         "raw_request_order_and_ids_paired":True,"new_profiles":sum(r["job"]["profile"] for r in results)})


if __name__=="__main__":
    analyze(Path(sys.argv[1]).resolve())
