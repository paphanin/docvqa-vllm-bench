"""Offline comparison of the three fresh, alternating pairs."""
import csv
from collections import defaultdict
from statistics import geometric_mean, mean

from bench.analysis import observed_run, paired_scores
from bench.files import DATA, atomic, file_hash, jsonl, keyed, read, rows, write
from bench.study import gate
from .campaign import differences
from .config_audit import audit_config_pair
from .results import coverage, phase, save_csv, verify_run


def build_report(campaign,plan):
    evaluation=keyed(rows(DATA/"eval_manifest.jsonl"))
    records=[]
    scores={"Q1":[], "P1":[]}
    dispatch=[]
    all_steps={"Q1":[], "P1":[]}
    configs={}
    for job in plan["jobs"]:
        path=campaign/"runs"/job["id"]
        if job["profile"]:
            continue
        summary,cov=verify_run(campaign,plan,job)
        obs,scored=observed_run(path,evaluation)
        arm,rep=job["arm"],job["pair"]
        scores[arm].append(scored)
        cfg=read(path/"resolved-config.json")
        configs[rep,arm]=cfg
        worker=read(path/"worker.json")
        cap=read(path/"capture.json")
        after=read(path/"counters-after.json")
        s=cov["all"]
        records.append({"pair":rep,"arm":arm,"run":job["id"], **{k:summary[k] for k in
            ("expected","attempted","completed","makespan_s","completed_per_s","p50_ready_s","p95_ready_s",
             "p50_first_s","p95_first_s","failures","truncations","prompt_tokens","output_tokens","outcome_anls","outcome_em")},
            "steps":s["steps"],"replayed_steps":s["replayed_steps"],"fallback_steps":s["fallback_steps"],
            "scheduled_tokens":s["scheduled_tokens"],"replayed_scheduled_tokens":s["replayed_scheduled_tokens"],
            "padding_tokens":s["padding_tokens"],"padded_tokens":s["padded_tokens"],
            "startup_s":read(path/"startup.json")["duration_ns"]/1e9,"capture_s":cap["duration_ns"]/1e9,
            "capture_device_delta_mib":cap["native_device_memory_change_bytes"]/2**20,
            "allocated_after_capture_mib":worker["cuda_allocated_bytes_after_capture"]/2**20,
            "reserved_after_capture_mib":worker["cuda_reserved_bytes_after_capture"]/2**20,
            "startup_peak_allocated_mib":worker["cuda_peak_allocated_bytes_startup"]/2**20,
            "through_run_peak_allocated_mib":after["peak_allocated_bytes"]/2**20,
            "sampled_device_peak_mib":obs["peak_device_mib"]})
        for i,step in enumerate(rows(path/"dispatch.jsonl"),1):
            all_steps[arm].append(step)
            dispatch.append({"run":job["id"],"pair":rep,"arm":arm,"step":i,**step})
    save_csv(campaign/"per-run.csv",records)
    jsonl(campaign/"evaluation-dispatch.jsonl",dispatch)
    groups=defaultdict(list)
    for row in dispatch:
        groups[row["pair"],row["arm"],phase(row),row["mode"],row["padded_tokens"]].append(row)
    shape_rows=[]
    for (rep,arm,label,mode,padded),steps in sorted(groups.items()):
        raw=[s["dispatch_tokens"] for s in steps]
        shape_rows.append({"pair":rep,"arm":arm,"phase":label,"mode":mode,"padded_tokens_per_step":padded,
                           "steps":len(steps),"observed_replay_steps":sum(bool(s["replay_marker"]) for s in steps),
                           "min_input_tokens":min(raw),"max_input_tokens":max(raw),"scheduled_tokens":sum(raw),
                           "added_padding_tokens":padded*len(steps)-sum(raw)})
    save_csv(campaign/"dispatch-shapes.csv",shape_rows)
    by_rep={(r["pair"],r["arm"]):r for r in records}
    pairs=[]
    for rep in (1,2,3):
        audit_config_pair(campaign,plan,rep)
        q,p=by_rep[rep,"Q1"],by_rep[rep,"P1"]
        pairs.append({"pair":rep,"order":" then ".join(r["arm"] for r in records if r["pair"]==rep),
            "Q1_run":q["run"],"P1_run":p["run"],"throughput_ratio_P1_over_Q1":p["completed_per_s"]/q["completed_per_s"],
            **{key+"_P1_minus_Q1":p[key]-q[key] for key in q if key not in ("pair","arm","run")}})
    save_csv(campaign/"paired-comparisons.csv",pairs)
    pages,ci=paired_scores(scores["Q1"],scores["P1"])
    jsonl(campaign/"paired-quality-by-page.jsonl",pages)
    def pooled(arm):
        sets=[keyed(run) for run in scores[arm]]
        return {**{k:mean(mean(run[sid][k] for run in sets) for sid in sets[0]) for k in ("outcome_anls","outcome_em")},
                **{k:sum(r[k] for r in records if r["arm"]==arm) for k in ("failures","truncations")}}
    qquality,pquality=pooled("Q1"),pooled("P1")
    ratio=geometric_mean(r["throughput_ratio_P1_over_Q1"] for r in pairs)
    qcov,pcov=(coverage(all_steps[a]) for a in ("Q1","P1"))
    quality={"Q1":qquality,"P1":pquality,"policy":plan["guardrail"],"passed":gate(qquality,pquality,plan["guardrail"]),
             "per_pair_pass":[gate(by_rep[r,"Q1"],by_rep[r,"P1"],plan["guardrail"]) for r in (1,2,3)],"paired":ci}
    quality["checks"]={"ANLS":ci["mean_delta_anls"]>=-plan["guardrail"]["max_anls_loss"]-1e-12,
                       "EM":ci["mean_delta_em"]>=-plan["guardrail"]["max_em_loss"]-1e-12,
                       "failures":pquality["failures"]<=qquality["failures"],
                       "truncations":pquality["truncations"]<=qquality["truncations"]}
    assert quality["passed"]==all(quality["checks"].values())
    write(campaign/"quality.json",quality)
    rawdiff={str(n):differences(configs[n,"Q1"],configs[n,"P1"]) for n in (1,2,3)}
    write(campaign/"resolved-evaluation-diffs.json",rawdiff)
    summary={"paired_geomean_P1_over_Q1":ratio,"pairs":pairs,"quality":quality,"dispatch":{"Q1":qcov,"P1":pcov},
             "dev_freeze_sha256":file_hash(campaign/"freeze.json")}
    write(campaign/"comparison.json",summary)
    def avg(arm,k):
        return mean(r[k] for r in records if r["arm"]==arm)
    def pct(val):
        return f"{100*val:.2f}%"
    devpaths=[campaign/"runs"/j["id"] for j in plan["jobs"] if j["profile"]]
    t=[read(p/"trace-verification.json") for p in devpaths]
    with (devpaths[1]/"trace-batches.csv").open() as stream:
        dev_batches=list(csv.DictReader(stream))
    pre,mixed=(next(s for s in dev_batches if s["phase"]==k and int(s["graph_launches"])>0) for k in ("prefill-only","mixed"))
    pos=sum(r["throughput_ratio_P1_over_Q1"]>1 for r in pairs)
    text=["# Broader prefill CUDA graphs on the fixed DocVQA evaluation set","",
        f"P1 {'increased' if ratio>1 else 'reduced'} completed throughput by **{pct(abs(ratio-1))}** on the geometric mean of three paired ratios ({ratio:.4f}× Q1). P1 was faster in {pos}/3 pairs and {'passed' if quality['passed'] else 'missed'} the quality guardrail. These are paired observations on previously evaluated pages using the desktop-shared RTX 5090. [Paired differences](paired-comparisons.csv) · [Quality](quality.json)","",
        f"Q1 used prefill captures at 1, 2, 4 and 8 tokens. P1 added 32, 320, 1,088 and 2,048. Both used official FP8 revision `{plan['identity']['revision']}`, vLLM 0.34.0 Model Runner V2, FULL_AND_PIECEWISE, decode captures for 1–4 requests, an 8,192-token compile range endpoint and a 2,048-token scheduler budget. Encoder graphs were off. The original launch supplied no conflicting explicit cap or legacy list. vLLM derived the new maximum and combined list. [Launch and resolved diff](config-diff.json)","",
        "| Pair | Run | Completed/s | Ready p50 / p95 (ms) | First content p50 / p95 (ms) | Completed | Fail / trunc | Output tokens | ANLS | EM |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        text.append(f"| {r['pair']} | [{r['arm']}](runs/{r['run']}/summary.json) | {r['completed_per_s']:.3f} | {1000*r['p50_ready_s']:.1f} / {1000*r['p95_ready_s']:.1f} | {1000*r['p50_first_s']:.1f} / {1000*r['p95_first_s']:.1f} | {r['completed']}/{r['expected']} | {r['failures']} / {r['truncations']} | {r['output_tokens']} | {r['outcome_anls']:.4f} | {r['outcome_em']:.4f} |")
    ratios=", ".join(f"{pair['throughput_ratio_P1_over_Q1']:.3f}×" for pair in pairs)
    tail=", ".join(f"{1000*pair['p95_ready_s_P1_minus_Q1']:+.1f}" for pair in pairs)
    text+=["",f"The three P1/Q1 throughput ratios were {ratios}. The paired changes in p95 answer-ready latency were {tail} ms. [All paired throughput, latency and resource differences](paired-comparisons.csv)","",
        f"Each pair used its archived 200-page order at C=4. The planned arm order was Q1/P1, P1/Q1, Q1/P1. Every row used a fresh unprofiled process. Throughput covers first submission through the final terminal outcome. Latency percentiles use completed requests. The failure-inclusive P1–Q1 differences averaged {ci['mean_delta_anls']:+.4f} ANLS and {100*ci['mean_delta_em']:+.2f} percentage points EM after averaging repetitions per page. The limits were 0.01 ANLS loss, 1 percentage point EM loss and zero additional failures or truncations. The three pairs share the same {ci['unique_pages']} pages from {ci['groups']} documents. [Frozen orders and controls](plan.json) · [Page-level pairs](paired-quality-by-page.jsonl) · [Guardrail checks and document-bootstrap intervals](quality.json)","",
        "## Actual graph execution and padding","",
        "| Evaluation arm | Batch type | Measured steps | Replay steps | Fallback steps | Replayed / scheduled tokens | Added padding tokens |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for arm, cov in (("Q1",qcov),("P1",pcov)):
        for k in ("prefill-only","mixed","decode-only","all"):
            v=cov[k]
            text.append(f"| {arm} | {k} | {v['steps']:,} | {v['replayed_steps']:,} | {v['fallback_steps']:,} | {v['replayed_scheduled_tokens']:,} / {v['scheduled_tokens']:,} | {v['padding_tokens']:,} |")
    ppad=pcov["all"]
    text+=["",f"P1 added {ppad['padding_tokens']:,} positions to {ppad['scheduled_tokens']:,} scheduled tokens ({pct(ppad['padding_tokens']/ppad['scheduled_tokens'])}). Both arms used the native V2 dispatcher and the original compiled model. A CPU record retained the returned descriptor for each nonempty step. One native PyTorch end-of-replay hook per captured shape marked a launched graph object on successful forwards. This counts batches with replay, including piecewise batches that also issued ordinary kernels. The matched observers used no per-step clock, synchronization or disk I/O. Their host overhead is included in both timings and was not measured separately. [All measured dispatches](evaluation-dispatch.jsonl) · [Padding and counts by shape](dispatch-shapes.csv)","",
        f"The separate 20-page development traces contained {t[0]['graph_launches']:,} Q1 and {t[1]['graph_launches']:,} P1 CUDA graph launches. P1 prefill step {pre['step']} dispatched {pre['dispatch_tokens']} tokens padded to {pre['padded_tokens']}. Mixed step {mixed['step']} dispatched {int(mixed['dispatch_tokens']):,} padded to {int(mixed['padded_tokens']):,}. In each example the trace distinguishes the graphed pieces and ordinary non-encoder kernels ({pre['graph_launches']} launches and {pre['ordinary_nonencoder_kernels']} ordinary kernels for prefill, {mixed['graph_launches']} and {mixed['ordinary_nonencoder_kernels']} for mixed). "
        +f"[Q1 traced steps](runs/{devpaths[0].name}/trace-batches.csv) · [P1 traced steps](runs/{devpaths[1].name}/trace-batches.csv) · [Q1 CUDA trace]({next((devpaths[0]/'traces').glob('rank0.*.json.gz')).relative_to(campaign).as_posix()}) · [P1 CUDA trace]({next((devpaths[1]/'traces').glob('rank0.*.json.gz')).relative_to(campaign).as_posix()}) · [P1 captured objects](runs/{devpaths[1].name}/captured-objects.json) · [Development gate](freeze.json)","",
        "| Added P1 capture size | Instantiated pieces | Dev steps with replay | Evaluation steps with replay | Extra evaluation token positions |",
        "|---:|---:|---:|---:|---:|"]
    objects=read(devpaths[1]/"captured-objects.json")
    for size in (32,320,1088,2048):
        pieces=next(g["instantiated_objects"] for g in objects if g["mode"]=="PIECEWISE" and g["tokens"]==size)
        dev_hits=sum(s["mode"]=="PIECEWISE" and int(s["padded_tokens"])==size and int(s["graph_launches"])>0 for s in dev_batches)
        hits=[s for s in all_steps["P1"] if s["replay_marker"]==["PIECEWISE",size]]
        text.append(f"| {size:,} | {pieces} | {dev_hits} | {len(hits)} | {sum(size-s['dispatch_tokens'] for s in hits):,} |")
    small=[r for r in dispatch if r["arm"]=="Q1" and r["prefill_requests"] and r["replay_marker"]]
    if len(small)==1:
        r=small[0]
        text+=["",f"Q1's one prefill-containing evaluation replay occurred in pair {r['pair']}, step {r['step']}. Its {r['prefill_tokens']} prefill and {r['decode_tokens']} decode tokens fit the existing {r['padded_tokens']}-token capture. [Recorded dispatch](runs/{r['run']}/dispatch.jsonl#L{r['step']})"]
    text+=["","## Startup and memory","",
        "| Mean over three fresh processes | Q1 | P1 | P1 minus Q1 |","|---|---:|---:|---:|"]
    for k,label in (("startup_s","Launch to verified ready (s)"),("capture_s","Native graph capture (s)"),
                    ("capture_device_delta_mib","Device memory change during capture (MiB)"),
                    ("allocated_after_capture_mib","PyTorch allocated after capture (MiB)"),
                    ("reserved_after_capture_mib","PyTorch reserved after capture (MiB)"),
                    ("through_run_peak_allocated_mib","PyTorch peak through measurement (MiB)"),
                    ("sampled_device_peak_mib","Sampled whole-device peak during measurement (MiB)")):
        q,p=(avg(arm,k) for arm in ("Q1","P1"))
        text.append(f"| {label} | {q:,.2f} | {p:,.2f} | {p-q:+,.2f} |")
    compile_dev=[read(d/"resolved-config.json")["compilation_config"]["compilation_time"] for d in devpaths]
    text+=["",f"Startup includes capture. Both preceded warm-up and client timing. Compilation took {compile_dev[0]:.2f} s in the Q1 development process and {compile_dev[1]:.2f} s in the first P1 process. The evaluation runs reused their compilation caches. Device-wide memory includes desktop activity. Through-run PyTorch peak includes startup. The KV pool remained 768 MiB of BF16 in 85 blocks of 64 tokens. [Per-run costs](per-run.csv) · [Annotated configuration diff](config-diff.json) · [Full paired evaluation configuration diffs](resolved-evaluation-diffs.json)","",
           "The comparison tests this one capture policy on a fixed workload. Three paired runs describe the observed throughput spread. The contributions of launch overhead, padded computation and scheduling to the timing differences remain unresolved.","",
           f"Regenerate this report offline in the pinned environment with `python -m prefill_graph.campaign report artifacts/prefill-graph/{campaign.name}`. [Run evidence checks](verification.json) · [Archive preservation](preservation.json) · [Replay counter source](source/observer.py)",""]
    atomic(campaign/"REPORT.md","\n".join(text).encode())
