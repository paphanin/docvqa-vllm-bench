"""Render the follow-up report from the retained unprofiled observations and review."""
import csv
import sys
from pathlib import Path

from bench.files import atomic, read, rows
from .campaign import RECOVERY

A="fixed200/analysis/"


def table_rows(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def interval(value):
    lo,hi=value["ci95"]
    return f"{value['mean']:.5f} [{lo:.5f}, {hi:.5f}]"


def render(c):
    d=c/"fixed200"
    out=d/"analysis"
    comp=read(out/"comparison.json")
    quality=comp["quality"]
    bounds=read(out/"document-bootstrap.json")["metrics"]["pooled"]
    changes=read(out/"answer-review.json")
    acct=read(out/"accounting.json")
    per=table_rows(out/"per-run.csv")
    pairs=table_rows(out/"all-paired-measures.csv")
    timeline={r["run"]:r for r in read(out/"timelines.json")}
    groups=changes["categories"]
    early=read(c/"interruptions/01-p1-Q1-followup01.json")
    initial=c/"runs"/early["attempt"]["id"]
    initial_start=read(initial/"startup.json")["duration_ns"]/1e9
    initial_model=read(initial/"worker.json")["model_memory_usage_bytes"]/2**20
    initial_device=max(float(s["memory.used [MiB]"]) for s in table_rows(initial/"gpu.csv") if s["query_status"]=="ok")
    relative_historical="../"+RECOVERY.name
    ratios=[p["ratio"] for p in comp["pairs"]]
    wins=sum(v>1 for v in ratios)
    verdict="passed" if quality["passed"] else "failed"
    q,n=(quality["pooled"][a] for a in ("Q1","N1"))
    delta_anls=quality["mean_delta_anls"]
    delta_em=quality["mean_delta_em"]
    lines=["# Recovered NVFP4 versus historical FP8 under unprofiled serving","",
       f"**Keep historical Q1 as the incumbent.** N1 {verdict} the quality guardrail on the previously evaluated fixed set. N1 ran faster in {wins}/3 fresh-process pairs. Its geometric-mean throughput ratio was **{comp['geometric_mean']:.4f}×**. Across all 200 pages, N1 minus Q1 was {delta_anls:+.5f} ANLS and {100*delta_em:+.2f} percentage points of exact match. [Paired results]({A}all-paired-measures.csv) · [Quality and guardrail]({A}quality.json)","",
       "The primary population is 200 pages from 171 source documents. Each of six fresh processes submitted all 200 pages at C=4. Each pair shared its exact page order and request bytes. The scorer, generation contract, model revisions, recovered packages, image preprocessing, KV allocation, scheduling and graph settings matched the recovered deployments. Both arms had encoder compilation and encoder graphs off. Each measured interval includes every request through the last terminal. [One-pass plan](fixed200/plan.json) · [Precollection freeze](fixed200/freeze.json) · [Protocol](fixed200/PROTOCOL.md)","",
       "Q1 served the official Qwen FP8 checkpoint at revision `9cdc6310a8cb`. N1 served the recovered mbehr90 NVFP4 checkpoint at `16341fefb0fc`. The comparison estimates the difference between these two deployments, including their checkpoint weights. [Full revision pins and controls](fixed200/plan.json) · [Installed package lock](fixed200/packages.txt)","",
       "## Paired serving results","",
       "| Pair and order | Q1 answers/s | N1 answers/s | N1/Q1 | Ready Δ p50 / p95 (ms) | First content Δ p50 / p95 (ms) | HTTP Δ p50 / p95 (ms) |",
       "|---|---:|---:|---:|---:|---:|---:|"]
    for p in pairs:
        def dif(k):
            return " / ".join(f"{1000*float(p[f'N1_minus_Q1_p{x}_{k}_s']):+.1f}" for x in (50,95))
        lines.append(f"| {p['pair']} · {p['order']} | {float(p['Q1_completed_per_s']):.3f} | {float(p['N1_completed_per_s']):.3f} | {float(p['N1_over_Q1_rate']):.4f} | {dif('ready')} | {dif('first')} | {dif('http')} |")
    lines+=["",f"Latency differences are N1 minus Q1. Throughput ratios ranged from {min(ratios):.4f}× to {max(ratios):.4f}×. The performance replications are the three process pairs. [All absolute and paired metrics]({A}all-paired-measures.csv)","",
       "| Pair · arm | Completed / attempted | Makespan (s) | Ready p50 / p95 (ms) | First content p50 / p95 (ms) | HTTP p50 / p95 (ms) | ANLS | EM | Fail / cap | Output tokens |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in per:
        def pct(kind):
            return " / ".join(f"{1000*float(r[f'p{p}_{kind}_s']):.1f}" for p in (50,95))
        lines.append(f"| [{r['pair']} · {r['arm']}]({A}{r['run']}/inspection.json) | {r['completed']}/{r['attempted']} | {float(r['makespan_s']):.3f} | {pct('ready')} | {pct('first')} | {pct('http')} | {float(r['outcome_anls']):.5f} | {float(r['outcome_em']):.5f} | {r['failures']} / {r['truncations']} | {r['output_tokens']} |")
    lines+=["",f"All six runs used {int(per[0]['prompt_tokens']):,} prompt tokens and executed 200 image items each. Percentiles use completed requests. The latency clock begins at client submission and the answer-ready clock ends after validation. The per-run file also gives raw text scores, failure-inclusive scores, dispatch counts and whole-device sampling coverage. [Per-run data]({A}per-run.csv) · [Run accounting]({A}accounting.json)","",
        "## Quality and stability","",
        "Each page contributes its mean over three unprofiled outcomes per arm, then the 200 pages receive equal weight. Brackets are percentile 95% intervals from 2,000 paired draws of source documents with replacement. Pages from a selected document stay together. The original scorer retains its existing case and whitespace rules. Punctuation remains in the scored answers.","",
        "| Metric (0–1) | Q1 mean [95% interval] | N1 mean [95% interval] | N1 minus Q1 [95% interval] |",
        "|---|---:|---:|---:|"]
    for key,label in (("outcome_anls","Failure-inclusive ANLS"),("outcome_em","Failure-inclusive EM"),("text_anls","Raw text ANLS"),("text_em","Raw text EM")):
        v=bounds[key]
        lines.append(f"| {label} | {interval(v['Q1'])} | {interval(v['N1'])} | {interval(v['N1_minus_Q1'])} |")
    intervals=[bounds[key]["N1_minus_Q1"]["ci95"] for key in ("outcome_anls","outcome_em")]
    if all(lo < -0.01 < hi < 0 for lo,hi in intervals):
        uncertainty=("Both paired intervals lie below zero and cross the permitted loss of 0.01. "
                     "The observed losses exceed the margin on both metrics. The interval estimates allow both smaller and larger losses than the margin.")
    else:
        uncertainty="The table gives each paired interval on the same 0–1 scale as the loss margin."
    lines+=["",f"The point rule permits at most 0.01 loss on each metric and zero additional failures or caps. Q1 recorded {q['failures']} failures and {q['truncations']} caps across 600 attempts. N1 recorded {n['failures']} and {n['truncations']}. {uncertainty} The intervals quantify document-level sampling uncertainty conditional on these runs. [Bootstrap and per-pair intervals]({A}document-bootstrap.json) · [Paired page scores]({A}paired-pages.jsonl)","",
        f"Verbatim text or terminal status differed in {changes['changed_instances']} of 600 matched instances across {len(changes['changed_pages'])} pages. The review covers all {changes['unique_combinations']} distinct changed combinations. Within the three repeats, Q1 varied on {len(changes['within_arm_variable_pages']['Q1'])} pages and N1 on {len(changes['within_arm_variable_pages']['N1'])}. [Full review with rationale and original scores]({A}changed-answers-reviewed.csv) · [Within-page variants]({A}page-outcomes.jsonl)","",
        "| Reviewed category | Matched instances | Distinct pages | N1 EM gains / losses | Contribution to pooled ANLS Δ |",
        "|---|---:|---:|---:|---:|"]
    for key,g in groups.items():
        lines.append(f"| {key.capitalize()} | {g['instances']} | {g['pages']} | {g['EM_wins']} / {g['EM_losses']} | {g['contribution_to_pooled_ANLS_delta']:+.5f} |")
    lines+=["",f"On page 52256, Q1 answered “BENEFIT COST RATIO” and N1 returned an archive URL in all three pairs. On page 4930, the answers gave the same date as `3-28-2001` and `3.28.2001`. The original scorer counted both kinds of changes. Page 5488 contributed to two categories across repetitions because N1 sometimes changed the amount and sometimes only changed its spacing. [Verbatim answers and references]({A}changed-answers-reviewed.csv) · [Contributions to the original scores]({A}answer-review.json)","",
        f"The recovery development gate remains failed. Its 20-page profiled N1 run quoted `unknown` on page 63202 and added a final period on page 54624. Q1 scored 1.00000 ANLS and 20/20 EM. N1 scored 0.98733 and 18/20, exceeding both original loss limits. Both unprofiled development runs matched 20/20. The recovered trace verified FP4 activation quantization and native GEMM across 53 real batches. These historical results supply secondary stability and execution evidence. [Archived failed gate]({relative_historical}/comparison/development-gate.json) · [Archived raw answer comparison]({relative_historical}/analysis/development-answers.csv) · [N1 execution trace]({relative_historical}/comparison/analysis/03-N1-on-recovery01/trace-evidence.json)","",
        "## Memory, startup and pauses","",
        "| Pair · arm | Model load (MiB) | Unique storage (MiB) | Worker allocated / reserved at end (MiB) | Worker peak / sampled device peak (MiB) | Startup / compile counter / capture / warmup (s) | Longest four-busy gap (s) |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in per:
        def nums(keys,precision):
            return " / ".join(f"{float(r[k]):.{precision}f}" for k in keys)
        lines.append(f"| {r['pair']} · {r['arm']} | {float(r['model_load_MiB']):,.0f} | {float(r['unique_storage_MiB']):,.0f} | {nums(('allocated_end_MiB','reserved_end_MiB'),0)} | {nums(('peak_worker_MiB','peak_device_serving_MiB'),0)} | {nums(('startup_s','compile_at_start_s','capture_s','warmup_s'),2)} | {float(r['longest_four_busy_no_terminal_s']):.3f} |")
    qload=float(next(r for r in per if r["arm"]=="Q1")["model_load_MiB"])
    nload=float(next(r for r in per if r["arm"]=="N1")["model_load_MiB"])
    refills=[v["largest_observable_vacancy_to_refill_ms"] for v in timeline.values()]
    lines+=["",f"N1 saved {(qload-nload)/1024:.3f} GiB of model-load allocation. KV stayed fixed at 768 MiB, with 85 BF16 blocks of 64 positions. Startup includes capture. The compile column is vLLM’s recorded decoder compile time at startup. Each process loaded cached compiled artifacts and recorded zero backend compilations. The sampled device peak includes desktop activity. [Per-run memory and startup]({A}per-run.csv) · [Q1 compiler counters](fixed200/runs/01-p1-Q1-200pg/compiler-startup.json) · [N1 compiler counters](fixed200/runs/02-p1-N1-200pg/compiler-startup.json)","",
        f"The pause rule flagged {acct['flagged_pauses']} interval of at least 2.5 s with all four requests outstanding and no terminal event. Across complete runs the longest observable vacancy-to-refill delay was {max(refills):.2f} ms. [Pauses and client refill evidence]({A}timelines.json)"]
    for v in timeline.values():
        for i,p in enumerate(v["flags"]):
            audit=read(out/v["run"]/"pause-audit.json")["pauses"][i]
            offsets=sorted((r["t_first_content"]-audit["start_ns"])/1e9 for r in audit["requests"] if r["t_first_content"] is not None)
            samples=audit["bracket_overlapping_gpu_samples"]
            idle=sum(float(s["utilization.gpu [%]"])==0 for s in samples if s["query_status"]=="ok")
            paired=list(p["partner_ready_or_failure_ms"].values())
            ranges=p["query_ranges"]
            def span(k):
                return "–".join(f"{x:g}" for x in ranges[k])
            lines.append(f"\nIn {v['run']}, all four slots were occupied for {p['seconds']:.3f} s starting {p['start_relative_s']:.3f} s after the first submission. First content arrived {', '.join(f'{1000*t:,.1f}' for t in offsets)} ms into the gap for the four requests. On the same four pages, N1’s answer-ready latencies ranged from {min(paired):.0f} to {max(paired):.0f} ms. The entire interval contributes to Q1’s reported makespan. [Request timeline]({A}{v['run']}/pause-audit.json)")
            lines.append(f"\nOf {len(samples)} overlapping GPU queries, {idle} recorded 0% device utilization. SM clocks ranged from {span('clocks.current.sm [MHz]')} MHz, power from {span('power.draw [W]')} W and temperature from {span('temperature.gpu [C]')} °C. The stage counters cover the whole run, and GPU samples cover the shared device. The records leave the cause of the pause and any competing activity unresolved. [Bracketed GPU samples](fixed200/runs/{v['run']}/gpu.csv) · [Server and client observations]({A}timelines.json)")
    lines+=["","## Interrupted long run","",
       f"The initial five-pass Q1 process opened {early['measured_HTTP_200_headers']} measured HTTP 200 streams before systemd’s 90-second init-scope stop timer killed the streaming client, vLLM and EngineCore. The client had saved zero terminal answer records. Its completed count, failure/cap counts, quality, latency and throughput are unknown. The {early['telemetry_count']} surviving GPU samples and server log are retained. The unit reported an OOM disposition at guest activation. The repeated kernel victim PIDs leave the origin of that state unresolved. [Interrupted run record](interruptions/01-p1-Q1-followup01.json) · [Systemd kill records](interruptions/unit-journal.txt) · [Raw server log](runs/01-p1-Q1-followup01/server.log)","",
       f"The interrupted control reached readiness in {initial_start:.2f} s, allocated {initial_model:,.0f} MiB at model load and sampled a whole-device peak of {initial_device:,.0f} MiB before the interruption. Its missing client timeline leaves serving pauses unknown. [Partial GPU telemetry](runs/01-p1-Q1-followup01/gpu.csv) · [Startup](runs/01-p1-Q1-followup01/startup.json)","",
       "Before any usable evaluation scores existed, the one-pass amendment fixed a complete, symmetric six-process schedule on the same orders. The six primary runs each completed on their first launch. All seven started measurements have an evidence record. The longer interrupted workload leaves five-pass steady-state performance unmeasured. [Original freeze](freeze.json) · [One-pass amendment](PROTOCOL-200.md) · [All attempts and historical integrity](verification.json)","",
       "## Recommendation",""]
    perf=("The throughput gain repeated in every pair, including the pair with N1 first." if wins==3 else
          f"The throughput gain occurred in {wins} of three pairs, so its direction varied across the collected pairs." if wins else
          "The three pairs showed no N1 throughput gain.")
    decision=("N1 is a lower-memory option with an observed quality pass on this set." if quality["passed"] else
              "N1’s observed losses in both ANLS and exact match exceed the deployment tolerances.")
    unpaused=[float(p["N1_over_Q1_rate"]) for p in pairs if all(not timeline[r["run"]]["flags"] for r in per if r["pair"]==p["pair"])]
    if unpaused and len(unpaused)<len(pairs):
        perf+=" In the pairs without a flagged pause, the N1 gains were "+ " and ".join(f"{(v-1)*100:.1f}%" for v in unpaused)+". Three pairs on this shared desktop leave the typical size of the gain uncertain."
    lines+=[f"**Retain historical Q1.** {decision} {perf} The document intervals describe the quality risk of that deployment choice. These observations apply to the shared RTX 5090 and C=4 on the previously evaluated pages. [Paired observations]({A}all-paired-measures.csv) · [Document-level uncertainty]({A}document-bootstrap.json) · [Reproduction](REPRODUCE.md)"]
    atomic(c/"REPORT.md",("\n".join(lines)+"\n").encode())


if __name__=="__main__":
    render(Path(sys.argv[1]).resolve())
