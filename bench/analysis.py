import csv
import json
from collections import defaultdict
from statistics import mean

import numpy as np

from .files import ART, CONFIG, DATA, ROOT, atomic, file_hash, jsonl, keyed, read, rel, rows, write
from .score import score


def percentile(values, p):
    return float(np.percentile(values,p)) if values else None


def summarize(records, scores):
    complete = [r for r in records if r["status"]=="completed"]
    end = [r["t_ready"] if r["t_ready"] is not None else r["t_failure"] for r in records]
    wall = (max(end)-min(r["t_submit"] for r in records))/1e9 if records else None
    out = {"expected":len(scores),"attempted":len(records),"completed":len(complete),
           "failed_requests":sum(r["status"]=="failed" for r in records),
           "empty":sum(r["status"]=="empty" for r in records),"missing":len(scores)-len(records),
           "truncations":sum(r["status"]=="truncated" for r in records),"makespan_s":wall}
    out["failures"] = out["failed_requests"] + out["empty"] + out["missing"]
    for key in ("text_anls","text_em","outcome_anls","outcome_em"):
        out[key] = mean(r[key] for r in scores)
    out["completed_per_s"] = len(complete)/wall if wall else None
    out["completed_exact_per_s"] = sum(r["outcome_em"] for r in scores)/wall if wall else None
    for name, field in (("ready","t_ready"),("http","t_response_end"),("first","t_first_content")):
        values = [(r[field]-r["t_submit"])/1e9 for r in complete if r[field] is not None]
        for p in (50,95):
            out[f"p{p}_{name}_s"] = percentile(values,p)
    out["failure_durations_s"] = [(r["t_failure"]-r["t_submit"])/1e9 for r in records if r["t_failure"] is not None]
    out["prompt_tokens"] = sum(r["prompt_tokens"] or 0 for r in records)
    out["output_tokens"] = sum(r["output_tokens"] or 0 for r in records)
    return out


def paired_scores(baselines, candidates):
    # One row per unique page. Pool repetitions within each page before
    # resampling the source document, retaining all pages of a sampled document.
    data = []
    bmaps, cmaps = ([keyed(run) for run in runs] for runs in (baselines,candidates))
    keys = set(bmaps[0])
    if any(set(m) != keys for m in bmaps+cmaps):
        raise ValueError("unpaired evaluated sample IDs")
    for key in sorted(keys):
        b,c = ([m[key] for m in maps] for maps in (bmaps,cmaps))
        record = {"sample_id":key,"source_group":b[0]["source_group"]}
        for name in ("outcome_em","outcome_anls"):
            record[name+"_delta"] = mean(r[name] for r in c)-mean(r[name] for r in b)
        record["em_losses"] = [i+1 for i,(x,y) in enumerate(zip(b,c)) if x["outcome_em"] and not y["outcome_em"]]
        record["em_gains"] = [i+1 for i,(x,y) in enumerate(zip(b,c)) if y["outcome_em"] and not x["outcome_em"]]
        data.append(record)
    groups = defaultdict(list)
    for r in data:
        groups[r["source_group"]].append([r["outcome_anls_delta"],r["outcome_em_delta"]])
    sums = np.array([np.sum(v,axis=0) for v in groups.values()])
    sizes = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(20261123)
    indices = rng.integers(0,len(sizes),(2000,len(sizes)))
    deltas = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)[:,None]
    ci = np.percentile(deltas,[2.5,97.5],axis=0)
    return data, {"groups":len(groups),"unique_pages":len(data),"bootstrap_draws":2000,
                  "mean_delta_anls":mean(r["outcome_anls_delta"] for r in data),
                  "mean_delta_em":mean(r["outcome_em_delta"] for r in data),
                  "anls_ci95":ci[:,0].tolist(),"em_ci95":ci[:,1].tolist()}


def observed_run(path, manifest):
    protocol = read(path/"protocol.json")
    expected = [manifest[k] for k in protocol["sample_order"]]
    records = rows(path/"measured/requests.jsonl")
    # Check the original artifacts, independent of cached aggregate summaries.
    for r in records:
        raw = (ROOT/r["raw_text_path"]).read_bytes().decode()
        if raw.strip() != r["answer"] or not (ROOT/r["raw_sse_path"]).is_file():
            raise ValueError(f"prediction disagrees with retained evidence in {path}")
    scores = score(expected, records)
    summary = summarize(records,scores)
    if read(path/"summary.json") != summary or rows(path/"scores.jsonl") != scores:
        raise ValueError(f"saved score or summary differs from regeneration in {path}")
    with (path/"gpu.csv").open() as f:
        telemetry = list(csv.DictReader(f,skipinitialspace=True))
    mem = next((k for k in telemetry[0] if k.startswith("memory.used")),None) if telemetry else None
    summary["peak_device_mib"] = max((float(r[mem]) for r in telemetry if r[mem].strip().isdigit()),default=None) if mem else None
    summary["weight_gib"] = read(path/"worker.json")["model_memory_usage_bytes"]/2**30
    return {**protocol,**summary,"run":rel(path)},scores


def fmt(x, digits=3):
    return "—" if x is None else f"{x:.{digits}f}"


def report():
    out = ART/"analysis"
    out.mkdir(parents=True,exist_ok=True)
    manifest = keyed([r for name in ("dev","eval") if (DATA/f"{name}_manifest.jsonl").exists()
                      for r in rows(DATA/f"{name}_manifest.jsonl")])
    measurements, failed, all_scores = [], [], {}
    for path in sorted((ART/"runs").glob("*")):
        if not (path/"outcome.json").is_file():
            continue
        outcome = read(path/"outcome.json")
        if outcome["state"] != "measured":
            failed.append({"run":rel(path),"reason":outcome["reason"]})
            continue
        item,sc = observed_run(path,manifest)
        measurements.append(item)
        all_scores[item["run"]]=sc
    jsonl(out/"runs.jsonl",measurements)
    write(out/"blocked.json",failed)
    final_groups = defaultdict(lambda:defaultdict(list))
    for m in measurements:
        if m["stage"]=="confirm":
            final_groups[m["campaign"]][m["condition"]].append(m)
    conclusions = []
    for campaign, conditions in final_groups.items():
        b = sorted(conditions["B0"],key=lambda r:r["repetition"])
        for name,other in conditions.items():
            c = sorted(other,key=lambda r:r["repetition"])
            if name=="B0" or [r["repetition"] for r in b] != [1,2,3] or [r["repetition"] for r in c] != [1,2,3]:
                continue
            pairs,ci = paired_scores([all_scores[r["run"]] for r in b],[all_scores[r["run"]] for r in c])
            before,after = ([keyed(rows(ROOT/m["run"]/"measured/requests.jsonl")) for m in ms] for ms in (b,c))
            for x,y in zip(b,c):
                if x["sample_order"] != y["sample_order"]:
                    raise ValueError("held-out sample orders differ")
            for page in pairs:
                k=page["sample_id"]
                changes=[]
                for x,y in zip(before,after):
                    if k not in x or k not in y:
                        changes.append(None)
                        continue
                    left,right=x[k],y[k]
                    if left["request_sha256"] != right["request_sha256"] or (left["prompt_tokens"] is not None and right["prompt_tokens"] is not None and left["prompt_tokens"] != right["prompt_tokens"]):
                        raise ValueError(f"unpaired serving inputs on {k}")
                    if left["status"]=="completed" and right["status"]=="completed":
                        changes.append(((right["t_ready"]-right["t_submit"])-(left["t_ready"]-left["t_submit"]))/1e9)
                    else:
                        changes.append(None)
                page["paired_ready_latency_change_s"]=changes
            pairfile = out/f"{campaign}-{name}-paired.jsonl"
            jsonl(pairfile,pairs)
            from .study import gate
            def pooled(ms):
                paired = [keyed(all_scores[m["run"]]) for m in ms]
                return {**{k:mean(mean(rep[sid][k] for rep in paired) for sid in paired[0]) for k in ("outcome_anls","outcome_em")},
                        **{k:sum(m[k] for m in ms) for k in ("failures","truncations")}}
            policy = read(CONFIG/"final_comparison.yaml")["guardrail"]
            conclusions.append({"campaign":campaign,"candidate":name,"guardrail_pass":gate(pooled(b),pooled(c),policy),
                "paired_file":rel(pairfile),**ci,"throughput_ratio_by_rep":[y["completed_per_s"]/x["completed_per_s"] for x,y in zip(b,c)],
                "p95_difference_s_by_rep":[y["p95_ready_s"]-x["p95_ready_s"] for x,y in zip(b,c)]})
    write(out/"comparisons.json",conclusions)
    lines = ["# DocVQA serving measurements","",
             "The primary clock starts at streaming HTTP submission and ends after answer validation. Throughput counts completed answers over the entire workload makespan. The latency columns describe completed requests. ANLS and exact match use the fixed expected denominator and range from 0 to 1.","",
             "| Stage | Config | Rep | C | Complete / expected | Fail / cap | p50 ready s | p95 ready s | Complete/s | Outcome ANLS | Outcome EM | Prompt / output tokens | Peak device MiB | Evidence |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in measurements:
        lines.append(f"| {r['stage']} | {r['condition']} | {r['repetition']} | {r['concurrency']} | {r['completed']} / {r['expected']} | {r['failures']} / {r['truncations']} | {fmt(r['p50_ready_s'])} | {fmt(r['p95_ready_s'])} | {fmt(r['completed_per_s'])} | {fmt(r['outcome_anls'])} | {fmt(r['outcome_em'])} | {r['prompt_tokens']} / {r['output_tokens']} | {fmt(r['peak_device_mib'],0)} | [run]({r['run']}/protocol.json) |")
    if not measurements:
        lines += ["","No inference workload has produced a measured run."]
    lines += ["","## Held-out comparison",""]
    for campaign,conditions in final_groups.items():
        lines += [f"Campaign `{campaign}` used fresh processes and the same request order within each repetition.","",
                  "| Configuration | Repetitions | Throughput range, completed/s | p95 range, s | Mean outcome ANLS | Mean outcome EM | Mean output tokens / request | Loaded weights, GiB |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name,ms in conditions.items():
            def span(key):
                vals=[m[key] for m in ms if m[key] is not None]
                return f"{min(vals):.3f}–{max(vals):.3f}" if vals else "—"
            lines.append(f"| {name} | {len(ms)} | {span('completed_per_s')} | {span('p95_ready_s')} | {mean(m['outcome_anls'] for m in ms):.4f} | {mean(m['outcome_em'] for m in ms):.4f} | {sum(m['output_tokens'] for m in ms)/sum(m['attempted'] for m in ms):.2f} | {mean(m['weight_gib'] for m in ms):.2f} |")
        lines += [""]
    for result in conclusions:
        ratios = result["throughput_ratio_by_rep"]
        lines.append(f"- {result['candidate']} {'passed' if result['guardrail_pass'] else 'missed'} the quality guardrail. Candidate/B0 throughput ratios ranged from {min(ratios):.3f} to {max(ratios):.3f}. Paired mean ANLS change was {result['mean_delta_anls']:+.4f}, with a 95% document-bootstrap interval of {result['anls_ci95']}. [Page-level gains and losses]({result['paired_file']})")
    if not conclusions:
        lines.append("Held-out acceptance requires three paired repetitions. No complete comparison is available.")
    lines += ["","The dataset consists of project-defined English subsets of the labeled validation release. The display shared the GPU. Results apply to closed-loop short-answer serving at the recorded concurrency.",
              "","[All run metrics, including HTTP completion, time to first content, failure durations and raw text scores](artifacts/analysis/runs.jsonl) · [Paired comparisons](artifacts/analysis/comparisons.json) · [Retained blocked attempts](artifacts/analysis/blocked.json)"]
    atomic(ROOT/"BENCHMARK_REPORT.md",("\n".join(lines)+"\n").encode())
    from .report_parts import profile_report, smoke_report
    if (ART/"study/smoke-1.json").exists():
        smoke_report()
    if (ART/"study/load.json").exists():
        profile_report(ROOT/read(ART/"study/load.json")["profile"])
    if measurements:
        figures([m for m in measurements if m["stage"]=="confirm"] or [m for m in measurements if m["stage"]=="load"])
    print(f"Regenerated {len(measurements)} measured runs, {len(failed)} blocked attempts, {len(conclusions)} comparisons.")


def figures(ms):
    if not ms:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest = ART/"figures"
    dest.mkdir(parents=True,exist_ok=True)
    groups = defaultdict(list)
    for m in ms:
        groups[f"{m['condition']} C{m['concurrency']}"].append(m)
    for key,label in (("p95_ready_s","Completed-request p95 answer-ready latency (s)"),
                      ("completed_per_s","Completed requests per second"),("outcome_anls","Failure-inclusive mean ANLS (0–1)"),
                      ("peak_device_mib","Peak sampled device memory (MiB)")):
        fig,ax = plt.subplots(figsize=(7,4),layout="constrained")
        for i,(name,runs) in enumerate(groups.items()):
            vals = [r[key] for r in runs if r[key] is not None]
            offsets = np.linspace(-.09,.09,len(vals)) if len(vals)>1 else [0]
            ax.scatter([i+x for x in offsets],vals,color="#125a71",s=45)
        ax.set_xticks(range(len(groups)),groups.keys())
        ax.set_xlim(-.5,len(groups)-.5)
        ax.set_ylabel(label)
        ax.grid(axis="y",alpha=.25)
        if key=="outcome_anls":
            ax.set_ylim(0,1.04)
        ax.set_title("Held-out repetitions" if ms[0]["stage"]=="confirm" else "Development load characterization")
        fig.savefig(dest/f"{key}.png",dpi=170)
        plt.close(fig)
    write(dest/"evidence.json",{"caption":"Each point is one fresh server run. Device memory includes the active desktop.",
                                "runs":[m["run"] for m in ms]})
