"""Render the bounded KV-pool comparison using only retained measurements."""
import argparse
import csv
from pathlib import Path

from bench.files import atomic, read, write


def records(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def formatted(value, digits=2, scale=1):
    return "unknown" if value in (None, "", "unknown") else f"{float(value) * scale:,.{digits}f}"


def cells(*values):
    return "| " + " | ".join(map(str, values)) + " |"


def write_md(path, lines):
    atomic(path, ("\n".join(lines) + "\n").encode())


def charts(c, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panel, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    panel.subplots_adjust(top=.72, bottom=.16, left=.08, right=.98, wspace=.30)
    panel.suptitle("Shared KV-pool capacity at eight concurrent clients", x=.065, y=.985,
                   ha="left", fontsize=18, weight="bold")
    panel.text(.065,.89,"Q1 FP8 weights  ·  BF16 KV  ·  200 pages per process", size=11)
    colors = {"K0": "#275678", "K1": "#a74613"}
    legend = [Line2D([], [], marker="o", linestyle="", markersize=8, color=colors[arm],
                     label=f"{arm}   {size} MiB") for arm, size in (("K0","768"),("K1","1,536"))]
    has_pauses = any(int(r["pause_count"]) for pair in pairs for r in pair.values())
    if has_pauses:
        legend.append(Line2D([], [], marker="*", linestyle="", color="#343434", markersize=12,
                             label="Recorded ≥2.5 s pause"))
    panel.legend(handles=legend, loc="upper left", bbox_to_anchor=(.052,.865), frameon=False,
                 ncols=len(legend), columnspacing=1.8)
    for ax, key, title, factor in zip(axes, ("completed_per_s","p95_ready_s"),
                                      ("Completed answers per second","p95 answer-ready latency (ms)"), (1,1000)):
        for i, pair in enumerate(pairs, start=1):
            x = [i-.10,i+.10]
            y = [float(pair[arm][key])*factor if pair[arm][key] not in ("",None) else None for arm in colors]
            if None not in y:
                ax.plot(x, y, color="#aaa", linewidth=1.25, zorder=1)
            for j, (arm, color) in enumerate(colors.items()):
                if y[j] is None:
                    continue
                marker = "*" if int(pair[arm]["pause_count"]) else "o"
                ax.scatter(x[j], y[j], marker=marker, color=color, s=145 if marker=="*" else 57, zorder=2)
        ax.set_title(title, fontsize=12, loc="left", pad=9)
        ax.set_xticks([1,2,3], ["Pair 1","Pair 2","Pair 3"])
        ax.set_xlim(.55,3.45)
        upper = ax.get_ylim()[1]
        ax.set_ylim(0, upper * 1.12)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", linewidth=.6, alpha=.28)
    dest = c / "figures/paired-performance.png"
    dest.parent.mkdir(exist_ok=True)
    panel.savefig(dest, dpi=180)
    plt.close(panel)


def development(c):
    dev = records(c / "analysis/development-runs.csv")
    if not dev:
        return []
    lines = ["## Development", "",
             "Each arm received 20 development pages after the fixed warmup. Development checked execution and pairing. The primary quality guardrail applies to the 200-page comparison.", "",
             cells("Arm","Completed / attempted","Answers/s","p95 ready (ms)","ANLS","EM","Peak client in flight","Pauses"),
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in dev:
        lines.append(cells(r["arm"],f"{r['completed']} / {r['attempted']}",formatted(r["completed_per_s"]),
                           formatted(r["p95_ready_s"],1,1000),formatted(r["outcome_anls"],4),
                           formatted(r["outcome_em"],4),r["peak_in_flight"],r["pause_count"]))
    return lines + ["","[Development measurements](analysis/development-runs.csv) · [Gate checks](analysis/development-gate.json)",""]


def evidence(c):
    files = [("Frozen plan and orders","plan.json"),("Requested changes","requested-diff.json"),
             ("Primary freeze","freeze.json"),("Resolved pair 1 differences","analysis/resolved-pair-1-diff.json"),
             ("Raw run records","runs"),("Launch sessions","sessions"),("Protected history","historical-integrity.json"),
             ("Rerun and regenerate","COMMANDS.md")]
    return " · ".join(f"[{name}]({path})" for name,path in files if (c/path).exists())


def mechanism(pairs):
    """Compare actual dispatch maxima with time-sampled admission and queue evidence."""
    def values(arm, field):
        raw = [p[arm][field] for p in pairs]
        if any(v in (None, "", "unknown") for v in raw):
            return []
        return [float(v) for v in raw]
    def span(items, digits):
        if not items:
            return "unavailable"
        low, high = min(items), max(items)
        return formatted(low, digits) if low == high else f"{formatted(low,digits)}–{formatted(high,digits)}"
    q0,q1 = (values(a,"queue_mean_ms") for a in ("K0","K1"))
    d0,d1 = (values(a,"dispatch_peak_requests") for a in ("K0","K1"))
    cap0,cap1 = (values(a,"usable_positions") for a in ("K0","K1"))
    text = f"The ordinary attention-state capacity was {span(cap0,0)} positions for K0 and {span(cap1,0)} for K1. "
    text += f"Maximum requests in a recorded dispatch were {span(d0,0)} for K0 and {span(d1,0)} for K1. "
    if q0 and q1:
        text += f"The per-run mean queue time was {span(q0,1)} ms for K0 and {span(q1,1)} ms for K1. "
    if d0 and d1 and q0 and q1 and all(y>x for x,y in zip(d0,d1)) and all(y<x for x,y in zip(q0,q1)):
        text += "The larger pool reached larger batches and had shorter queues in every pair."
    elif d0 and d1 and all(y==x for x,y in zip(d0,d1)):
        text += "Peak batch participation was identical across pool sizes. The maxima alone cannot establish whether batches filled differently over time."
    else:
        text += "These records describe realized scheduling and queueing. They leave the contribution of each mechanism to end-to-end timing unresolved."
    pre0, pre1 = (values(a,"preemptions") for a in ("K0","K1"))
    first0, first1 = (values(a,"p50_first_s") for a in ("K0","K1"))
    tail0, tail1 = (values(a,"p95_ready_s") for a in ("K0","K1"))
    if pre0 and pre1 and q0 and q1 and first0 and first1 and tail0 and tail1:
        if (sum(pre0)>0 and sum(pre1)==0 and all(y<x for x,y in zip(q0,q1))
                and all(y<x for x,y in zip(first0,first1)) and all(y>x for x,y in zip(tail0,tail1))):
            improvements = [(x-y)*1000 for x,y in zip(first0,first1)]
            regressions = [(y-x)*1000 for x,y in zip(tail0,tail1)]
            text += (f" K0 recorded {sum(pre0):.0f} preemptions across the three runs and K1 recorded zero. "
                     f"K1 shortened median time to first content by {span(improvements,0)} ms. "
                     f"Its p95 answer-ready latency increased by {span(regressions,0)} ms in every pair.")
    return text + " [Capacity data and per-run counter deltas](analysis/per-run.csv)"


def startup_amendment(c):
    if not (c/"startup-amendment.md").exists():
        return []
    return ["The first K0 startup stopped before readiness and served zero requests. The WSL journal records SIGKILL of the driver and vLLM processes when the 90-second init.scope stop timer expired. Before the interruption, 25.71 seconds of cold language compilation populated the disk cache. The first launcher selected the pinned Python directly and logged unavailable FlashInfer sampling kernels. The corrected launcher activated the pinned environment for both measured arms. Subsequent startup times were measured with that disk cache already populated. [Startup amendment](startup-amendment.md) · [Journal](startup-diagnosis.log) · [Original startup log](startup-attempt-1/runs/server.log)", ""]


def capacity_note(c):
    supplement = c / "development-capacity.json"
    if not supplement.exists():
        return []
    arms = {r["arm"]:r for r in read(supplement)["runs"]}
    def model_capacity(a):
        r = arms[a]
        return f"{r['allocated_blocks']} × {r['positions_per_block']} = {r['engine_reported_positions']:,} positions for {a}"
    note = (f"The engine reports nominal capacities of {model_capacity('K0')} and {model_capacity('K1')}. "
            f"Model Runner V2 reserves one null block in each pool. That leaves {arms['K0']['ordinary_positions']:,} and "
            f"{arms['K1']['ordinary_positions']:,} ordinary positions for request attention state. The occupancy gauge also excludes the null block. "
            "The sealed development CSV uses the engine’s nominal count in its original usable_positions column. "
            "[Development capacity evidence](development-capacity.json)")
    if (c/"installed-block-pool.txt").exists():
        note += " · [Installed block allocator](installed-block-pool.txt)"
    return [note, ""]


def incomplete(c, reason):
    lines = ["# KV-pool capacity at C=8", "", "**The planned capacity comparison is incomplete.** " + reason, "",
             "Historical Q1 at C=4 remains a separate documented result. The incomplete experiment leaves the deployment choice between a 768 MiB and a 1,536 MiB BF16 KV pool at C=8 unresolved.", ""]
    lines.extend(startup_amendment(c))
    lines.extend(development(c))
    lines.extend(capacity_note(c))
    lines += ["## Retained attempts", "",
              cells("Attempt","Persisted terminal records","Saved throughput (answers/s)","Evidence"), "|---|---:|---:|---|"]
    attempts = sorted((c/"runs").glob("*/"))
    for path in attempts:
        req = path/"measured/requests.jsonl"
        count = str(len(req.read_text(encoding="utf8").splitlines())) if req.exists() else "unavailable"
        summary = read(path/"summary.json") if (path/"summary.json").exists() else {}
        files = [f"[{n}](runs/{path.name}/{n})" for n in ("summary.json","outcome.json","server.log","gpu.csv","gauge-samples.jsonl","launch.json") if (path/n).exists()]
        lines.append(cells(path.name,count,formatted(summary.get("completed_per_s")), " · ".join(files) or f"[Run directory](runs/{path.name})"))
    if not attempts:
        lines += ["", "Collection stopped before a run directory was created."]
    lines += ["","The primary plan calls for six fresh processes and 600 requests per arm. Surviving results above retain their actual denominators. Missing records leave the corresponding outcomes unknown.", "",evidence(c)]
    write_md(c/"REPORT.md",lines)


def complete(c):
    out = c / "analysis"
    comp = read(out/"comparison.json")
    runs = records(out/"per-run.csv")
    assert len(runs)==6 and len({r["run"] for r in runs})==6
    pairs = [{r["arm"]:r for r in runs if int(r["pair"])==i} for i in (1,2,3)]
    assert all(set(p)=={"K0","K1"} for p in pairs)
    paired = records(out/"paired.csv")
    stats = read(out/"document-bootstrap.json")
    quality = comp["quality"]
    ratios = [float(p["ratio"]) if p["ratio"] else None for p in paired]
    wins = sum(float(p["K1"]["completed_per_s"]) > float(p["K0"]["completed_per_s"]) for p in pairs)
    tail_wins = sum(float(p["K1"]["p95_ready_s"]) < float(p["K0"]["p95_ready_s"]) for p in pairs
                    if all(p[a]["p95_ready_s"] for a in ("K0","K1")))
    verdict = "passed" if quality["passed"] else "failed"
    if not quality["passed"]:
        headline = "Retain the 768 MiB control at C=8."
    elif wins==3 and tail_wins==3:
        headline = "Use the 1,536 MiB pool for this C=8 workload."
    elif wins==3:
        headline = "The larger pool increased throughput with a mixed latency tradeoff."
    else:
        headline = "Retain the 768 MiB control. A repeatable throughput gain was not established."
    gm = comp["geometric_mean"]
    rate_statement = f"Its geometric-mean K1/K0 throughput ratio was {gm:.3f}×." if gm is not None else "One or more zero completed rates leave the geometric-mean ratio unavailable."
    lines = ["# Q1 FP8 serving at C=8 with two BF16 KV budgets", "", f"**{headline}** K1 delivered higher throughput in {wins}/3 pairs. {rate_statement} Its p95 answer-ready latency was lower in {tail_wins}/3 pairs. K1 {verdict} the fixed-set quality guardrail. [Paired data](analysis/paired.csv) · [Quality and decision](analysis/comparison.json)","",
             "Both arms used the same Q1 FP8 revision, BF16 KV layout, scheduler budget of 2,048 tokens, 1,152-token context limit and eight server sequence slots. The treatment doubled the shared pool budget. Each pair replayed one identical order of the previously evaluated 200 pages after the same 24-request warmup. The display shared the RTX 5090. [Plan and orders](plan.json) · [Actual settings](analysis/resolved-pair-1-diff.json)", "",
             "## Paired serving results", "",
             "Each cell shows **K0 → K1**, from 768 to 1,536 MiB of BF16 KV. Rates include every timed pause and the final drain. Latencies describe completed requests.", "",
             cells("Pair · order","Completed answers/s","K1/K0","Ready p50 (ms)","Ready p95 (ms)","First p50 (ms)","First p95 (ms)","Busy pauses K0 / K1"),
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def both(p,k,digits=2,scale=1):
        return " → ".join(formatted(p[a][k],digits,scale) for a in ("K0","K1"))
    for i,(p,ratio) in enumerate(zip(pairs,ratios),1):
        lines.append(cells(f"{i} · {paired[i-1]['order']}",both(p,"completed_per_s"),f"{ratio:.3f}×" if ratio is not None else "unknown",
                           *[both(p,k,1,1000) for k in ("p50_ready_s","p95_ready_s","p50_first_s","p95_first_s")],
                           f"{p['K0']['pause_count']} / {p['K1']['pause_count']}"))
    charts(c,pairs)
    lines += ["", "![Measured throughput and p95 latency for each fresh-process pair](figures/paired-performance.png)", "",
              "The performance replications are the three fresh-process pairs. The workload has no prespecified numerical latency target. [Talk table](analysis/talk-table.csv) · [Absolute HTTP completion times, token counts and memory](analysis/per-run.csv) · [Paired differences](analysis/paired.csv)", "",
              "## Quality", "",
              "The original scorer processes emitted punctuation and applies its original case and whitespace rules. Each of the 200 pages has equal weight after its three outcomes per arm are averaged. The paired 95% intervals use 2,000 bootstrap draws of the 171 source documents, retaining all pages from a selected document.", "",
              cells("Scope","K0 ANLS → K1 ANLS","Δ ANLS [95% interval]","K0 EM → K1 EM","Δ EM [95% interval]"),
              "|---|---:|---:|---:|---:|"]
    def interval(data,name):
        lo,hi=data[name+"_ci95"]
        return f"{data['mean_delta_'+name]:+.5f} [{lo:+.5f}, {hi:+.5f}]"
    for i,p in enumerate(pairs,1):
        s=stats[f"pair_{i}"]
        lines.append(cells(f"Pair {i}",both(p,"outcome_anls",5),interval(s,"anls"),both(p,"outcome_em",5),interval(s,"em")))
    lines.append(cells("Pooled",both(quality["pooled"],"outcome_anls",5),interval(stats["pooled"],"anls"),
                       both(quality["pooled"],"outcome_em",5),interval(stats["pooled"],"em")))
    inside = [name.upper() for name in ("anls","em") if stats["pooled"][name+"_ci95"][0] >= -.01-1e-12]
    uncertainty = ("Both pooled intervals exclude losses larger than 0.01." if len(inside)==2 else
                   f"Only the {inside[0]} pooled interval excludes losses larger than 0.01." if inside else
                   "Both pooled intervals include losses larger than 0.01.")
    def tally(arm,key):
        return sum(int(p[arm][key]) for p in pairs)
    lines += ["", f"The point rule permits an absolute loss of 0.01 on each metric and no increase in failures or truncations. K0 completed {tally('K0','completed')}/600 with {tally('K0','failures')} failures and {tally('K0','truncations')} truncations. K1 completed {tally('K1','completed')}/600 with {tally('K1','failures')} failures and {tally('K1','truncations')} truncations. {uncertainty} Raw text ANLS was {both(quality['pooled'],'text_anls',5)} and raw exact match was {both(quality['pooled'],'text_em',5)}. [Bootstrap results](analysis/document-bootstrap.json) · [Per-run scores](analysis/per-run.csv)", "",
              "## What changed on the server", "",
              cells("Arm and pair","Nominal / ordinary positions (allocated blocks)","KV occupancy peak¹","Running / waiting peak¹","Requests / tokens in largest scheduled batches²","Mean queue (ms)","Preemptions","Peak worker / device¹ (MiB)","Startup / capture / warmup (s)"),
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        occ=formatted(r["sampled_peak_kv_fraction"],1,100)
        lines.append(cells(f"{r['arm']} · {r['pair']}",f"{formatted(r['nominal_positions'],0)} / {formatted(r['usable_positions'],0)} ({r['KV_blocks']})",
                           "unknown" if occ=="unknown" else occ+"%",f"{formatted(r['sampled_peak_running'],0)} / {formatted(r['sampled_peak_waiting'],0)}",
                           f"{formatted(r['dispatch_peak_requests'],0)} / {formatted(r['dispatch_peak_tokens'],0)}",
                           formatted(r["queue_mean_ms"]),formatted(r["preemptions"],0),
                           f"{formatted(r['peak_worker_MiB'],0)} / {formatted(r['peak_device_serving_MiB'],0)}",
                           " / ".join(formatted(r[k]) for k in ("startup_s","capture_s","warmup_s"))))
    lines += ["", "¹ Occupancy, running/waiting gauges and whole-device memory are sampled peaks. The worker peak comes from the allocator. The device includes desktop activity. ² Maximum request count and maximum scheduled tokens are separate maxima across recorded dispatches. Startup includes capture. [Raw run evidence](runs) · [Per-run capacity and latency](analysis/per-run.csv)", "", mechanism(pairs), ""]
    lines.extend(capacity_note(c))
    def deltas(key):
        return ", ".join(f"{float(p['delta_'+key]):+,.0f}" if p["delta_"+key] else "unknown" for p in paired)
    lines += [f"In pairs 1, 2 and 3 respectively, K1 minus K0 peak worker allocation was {deltas('peak_worker_MiB')} MiB. "
              f"The corresponding changes in sampled whole-device peak were {deltas('peak_device_serving_MiB')} MiB. [Paired memory differences](analysis/paired.csv)", ""]
    notices = sum(int(r["measured_compiler_notices"]) for r in runs)
    lines += [f"The six primary serving windows contained {notices} compiler, capture or autotuning log notices. The inspection files retain the matching lines and each run’s queue histogram deltas. [Per-run inspections](analysis)", ""]
    flags = [(r,int(r["pause_count"])) for r in runs if int(r["pause_count"])]
    if flags:
        lines += ["The 2.5-second completion-gap rule flagged " + ", ".join(f"{n} in {r['run']}" for r,n in flags)
                  + ". Each flagged interval is included in full. " + " · ".join(f"[{r['run']} pause record](analysis/{r['run']}/pause-audit.json)" for r,n in flags), ""]
        historical = {"dv-val-55468","dv-val-47582","dv-val-6769","dv-val-43653"}
        for r,_ in flags:
            ref = f"analysis/{r['run']}/pause-audit.json"
            for gap in read(c/ref)["pauses"]:
                pages = {req["page_id"] for req in gap["requests"]}
                overlap = len(pages & historical)
                samples = [s for s in gap["bracket_overlapping_gpu_samples"]
                           if s["query_status"]=="ok" and s.get("utilization.gpu [%]") not in ("unknown","",None)]
                zero = sum(float(s["utilization.gpu [%]"])==0 for s in samples)
                lines += [f"Pair {r['pair']} {r['arm']} had a {gap['seconds']:.3f}-second interval with all eight clients busy. "
                          f"It included {overlap} of the four page IDs from the historical Q1 pause. "
                          f"Of {len(samples)} overlapping whole-device utilization readings, {zero} were 0%. "
                          f"The cause remains unknown. [Request clocks and GPU readings]({ref})", ""]
    else:
        lines += ["No measured primary interval crossed 2.5 seconds with all eight client slots busy and no terminal event. [Gap and refill measurements](analysis/per-run.csv)", ""]
    lines += [f"The longest gap between consecutive completions was {max(float(r['longest_terminal_gap_s']) for r in runs):.3f} s and the longest measured delay to refill a free slot was {max(float(r['max_refill_ms']) for r in runs):.2f} ms. Peak in-flight requests ranged from {min(int(r['peak_in_flight']) for r in runs)} to {max(int(r['peak_in_flight']) for r in runs)} across primary processes. [Client and scheduler records](analysis/per-run.csv)", ""]
    lines.extend(development(c))
    lines.extend(startup_amendment(c))
    lines += ["## Scope and evidence", "",
              "The observations apply to Q1 FP8 on this shared RTX 5090, the previously evaluated fixed set and eight offered clients. The historical four-client deployment remains a separate result. Maximum attainable GPU throughput and other KV budgets were outside this comparison.", "",evidence(c)]
    write_md(c/"REPORT.md",lines)


def render(c, reason=None):
    c=Path(c).resolve()
    if reason:
        target=c/"report-blocker.json"
        if target.exists() and read(target)["reason"]!=reason:
            raise ValueError("A different blocker has already been recorded for this report.")
        write(target,{"reason":reason})
    if (c/"report-blocker.json").exists():
        incomplete(c,read(c/"report-blocker.json")["reason"])
    else:
        complete(c)
    print(c/"REPORT.md")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign",type=Path)
    cli.add_argument("--blocker",help="Retain this reason and report the incomplete comparison.")
    args=cli.parse_args()
    render(args.campaign,args.blocker)
