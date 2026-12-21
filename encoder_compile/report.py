"""Build the decision from retained outcomes, including incomplete campaigns."""
import re
import subprocess
import sys
from pathlib import Path
from statistics import geometric_mean, mean

from bench.analysis import paired_scores
from bench.data import verify as verify_inputs
from bench.files import ROOT, atomic, digest, encode, file_hash, jsonl, read, rel, rows, write
from bench.study import gate
from matched_profile.analysis import activity_rows
from matched_profile.timeline import save_csv
from .analysis import config_audit, inspect
from .blocker import stopped_startup
from .plan import FLAG, inventory


def plots(campaign, pairs, profs, quality):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest=campaign/"analysis"
    colors=["#236380","#a35b38","#448262"]
    if pairs:
        fig,axes=plt.subplots(1,2,figsize=(8,3.4),layout="constrained")
        for ax,k,label in zip(axes,("completed_per_s","p95_ready_s"),("Completed answers/s","p95 answer-ready latency (ms)")):
            for p,color in zip(pairs,colors):
                vals=[p[a][k]*(1000 if k.endswith("_s") else 1) for a in ("Q1","E1")]
                ax.plot([0,1],vals,"o-",color=color,label=f"Pair {p['pair']}")
            ax.set(xlim=(-.25,1.25),xticks=[0,1],xticklabels=["Q1","E1"],ylabel=label)
            ax.grid(axis="y",alpha=.25)
        axes[0].legend(frameon=False,fontsize=8)
        fig.savefig(dest/"paired-serving.png",dpi=160)
        plt.close(fig)
    if len(profs)==2:
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        cats=["matrix","attention","named fused Triton kernels","other"]
        for i,(arm,color) in enumerate(zip(("Q1","E1"),colors)):
            r=profs[arm]
            vals=[r["encoder_kernel_ms"].get(k,0) for k in cats]+[r["trace"]["worker_summed_ms"]["nonencoder forward kernels"]]
            ax.bar([j+(i-.5)*.37 for j in range(5)],vals,.37,label=arm,color=color)
        ax.set(xticks=range(5),xticklabels=["Vision\nmatrix","Vision\nattention","Vision\nnamed fused","Vision\nother","Non-encoder\nforward"],ylabel="Summed kernel duration (ms)")
        ax.legend(frameon=False)
        ax.grid(axis="y",alpha=.25)
        fig.savefig(dest/"device-activity.png",dpi=160)
        plt.close(fig)
    if quality:
        fig,ax=plt.subplots(figsize=(6.2,2.5),layout="constrained")
        for i,(key,label) in enumerate((("anls","ANLS"),("em","Exact match"))):
            val=quality["mean_delta_"+key]
            lo,hi=quality[key+"_ci95"]
            ax.hlines(i,lo,hi,color=colors[0],lw=2)
            ax.scatter([val],[i],color=colors[0])
        ax.axvline(0,color="0.4",lw=1)
        ax.axvline(-.01,color=colors[1],ls="--",label="Loss tolerance")
        ax.set(yticks=[0,1],yticklabels=["ANLS","Exact match"],xlabel="E1 minus Q1, page-averaged difference (95% document bootstrap)",ylim=(-.6,1.6))
        ax.legend(frameon=False,fontsize=8)
        fig.savefig(dest/"paired-quality.png",dpi=160)
        plt.close(fig)


def pair_result(campaign,plan,q,e):
    qj,ej=q["job"],e["job"]
    n=qj["pair"]
    cfg=config_audit(campaign,plan,qj,ej)
    write(campaign/f"resolved-pair-{n}-diff.json",cfg)
    x,y=q["summary"],e["summary"]
    delta={f"{k[:-2]}_ms":1000*(y[k]-x[k]) for k in x if k.startswith(("p50_","p95_"))}
    return {"pair":n,"Q1":x,"E1":y,"Q1_run":qj["id"],"E1_run":ej["id"],"order_sha256":qj["order_sha256"],
            "ratio":y["completed_per_s"]/x["completed_per_s"],"delta":{**delta,**{k:y[k]-x[k] for k in ("outcome_anls","outcome_em","output_tokens","failures","truncations","prompt_tokens")}},
            "resource_deltas":{k:e["resources"][k]-q["resources"][k] for k in q["resources"] if e["resources"][k] is not None and q["resources"][k] is not None},
            "pair_quality_pass":gate(x,y,plan["guardrail"]),"control_pass":cfg["passed"],"warmed_serving":q["steady"] and e["steady"]}


def quality_result(campaign,plan,evaluation):
    scored={a:[rows(campaign/"runs"/evaluation[i,a]["job"]["id"]/"scores.jsonl") for i in (1,2,3)] for a in ("Q1","E1")}
    paired,ci=paired_scores(scored["Q1"],scored["E1"])
    jsonl(campaign/"analysis/paired-pages.jsonl",paired)
    pooled={}
    for a,runs in scored.items():
        pages=[{r["sample_id"]:r for r in run} for run in runs]
        pooled[a]={k:mean(mean(p[sid][k] for p in pages) for sid in pages[0]) for k in ("outcome_anls","outcome_em")}
        pooled[a].update({k:sum(evaluation[n,a]["summary"][k] for n in (1,2,3)) for k in ("failures","truncations")})
    assert ci["unique_pages"]==200 and ci["groups"]==171
    return {**ci,"seed":20261123,"pooled":pooled,"passed":gate(pooled["Q1"],pooled["E1"],plan["guardrail"]),"guardrail":plan["guardrail"]}


def report(campaign,plan):
    dest=campaign/"analysis"
    dest.mkdir(exist_ok=True)
    results=[]
    blocked=[]
    for job in plan["jobs"]:
        path=campaign/"runs"/job["id"]
        if not (path/"outcome.json").is_file():
            continue
        outcome=read(path/"outcome.json")
        if outcome["state"]=="measured":
            results.append(inspect(campaign,plan,job))
        else:
            blocked.append({**job,**outcome})
    all_rows=[]
    for r in results:
        j=r["job"]
        all_rows.append({"run":j["id"],"arm":j["arm"],"pair":j["pair"],"profile":j["profile"],
                         **r["summary"],**r["resources"],"warmed_serving":r["steady"],"audit_passed":all(r["checks"].values())})
    if all_rows:
        save_csv(dest/"per-run.csv",all_rows)
    profs={r["job"]["arm"]:r for r in results if r["job"]["profile"]}
    dev={r["job"]["arm"]:r for r in results if not r["job"]["pair"] and not r["job"]["profile"]}
    diagnostic=[]
    for r in results:
        if not r["job"]["pair"]:
            diagnostic+=activity_rows({**r,"condition":r["job"]["arm"],"profile":r["job"]["profile"],"run":r["job"]["id"]})
    if diagnostic:
        save_csv(dest/"activity.csv",diagnostic)
    evaluation={(r["job"]["pair"],r["job"]["arm"]):r for r in results if r["job"]["pair"]}
    pairs=[pair_result(campaign,plan,evaluation[n,"Q1"],evaluation[n,"E1"]) for n in (1,2,3) if (n,"Q1") in evaluation and (n,"E1") in evaluation]
    quality=quality_result(campaign,plan,evaluation) if len(pairs)==3 else None
    gmean=geometric_mean([p["ratio"] for p in pairs]) if pairs else None
    faster=sum(p["ratio"]>1 for p in pairs)
    validity=all(all(r["checks"].values()) for r in results) and all(p["control_pass"] for p in pairs)
    if len(pairs)==3:
        if not validity:
            decision="Inconclusive"
        elif all(p["warmed_serving"] for p in pairs) and quality["passed"] and faster>=2 and gmean>1:
            decision="Review E1 throughput, latency and resource tradeoffs"
        else:
            decision="Keep Q1"
    else:
        decision="Blocked before confirmation" if not pairs else "Incomplete confirmation"
    companion={a:{"off_rps":dev[a]["summary"]["completed_per_s"],"on_rps":r["summary"]["completed_per_s"],
                  "on_over_off_rps":r["summary"]["completed_per_s"]/dev[a]["summary"]["completed_per_s"],
                  "on_minus_off_p95_ms":1000*(r["summary"]["p95_ready_s"]-dev[a]["summary"]["p95_ready_s"])} for a,r in profs.items() if a in dev}
    summary={"decision":decision,"paired_geomean":gmean,"faster_pairs":faster,"pairs":pairs,"quality":quality,
             "perturbation":companion,"blocked_jobs":blocked,"measured_processes":len(results),"measured_requests":sum(r["summary"]["attempted"] for r in results)}
    if pairs:
        save_csv(dest/"paired-comparisons.csv",[{"pair":p["pair"],"ratio_E1_over_Q1":p["ratio"],**p["delta"],**p["resource_deltas"],
                  "quality_pass":p["pair_quality_pass"],"controls_pass":p["control_pass"],"warmed_serving":p["warmed_serving"]} for p in pairs])
    plots(campaign,pairs,profs,quality)
    stop=None
    if len(blocked)==1 and blocked[0]["id"]==plan["jobs"][1]["id"]:
        stop=stopped_startup(campaign,plan,*plan["jobs"][:2])
    if stop:
        summary.update(recommendation="Keep Q1",native_execution_gate="blocked",blocker="analysis/startup-blocker.json",
                       reason=stop["reason"],confirmation_pairs_completed=0)
        render_startup_stop(campaign,plan,results[0],stop)
    else:
        render(campaign,plan,summary,results,profs,dev)
    write(dest/"comparison.json",summary)
    return summary


def render_startup_stop(campaign,plan,control,stop):
    q,e=stop["Q1"],stop["E1"]
    x,z=control["summary"],control["resources"]
    ev=stop["evidence"]
    def num(key,pattern):
        return float(re.search(pattern,ev[key][0]["text"]).group(1))
    e_transform=num("patch_transform",r"transform time: ([\d.]+)")
    weights=num("weights",r"took ([\d.]+) GiB")
    load=num("weights",r"and ([\d.]+) seconds")
    adm=read(campaign/"runs"/e/"admission.json")
    m=control["server_request_means"]
    info=read(campaign/"runs"/q/"vision-identity.json")
    old=plan["archived_resolved"]
    startup_diff=read(campaign/"resolved-startup-diff.json")
    assert startup_diff["passed"]
    lines=["# Native vision-encoder compilation on DocVQA","",
      "## 1. Decision","","**Keep Q1. E1 failed its native startup gate.** The first E1 process stopped while compiling patch embedding during the runner’s synthetic memory-sizing pass. Its encoder backend requires the final compile-range endpoint to equal the scheduler token budget. This experiment fixes those values at **8,192 and 2,048**. E1 served zero requests. The effect on serving latency, throughput and answer quality remains unknown. [Native traceback](runs/"+e+"/server.log) · [Stop decision](development-gate.json)","",
      "## 2. What changed","","The only requested treatment was adding `compile_mm_encoder=true` to the archived Q1 compilation object. The two actual engine-initialization records differ only in the resolved flag, false versus true. Both initially log a native endpoint of 2,048. The original benchmark worker then applies the shared decoder endpoint of 8,192 before model initialization. The live Q1 worker and the archived Q1 worker both recorded 8,192. E1’s effective value follows from the identical worker assignment and its recorded launch. Startup stopped before E1 could export its final worker configuration. [Requested diff](requested-diff.json) · [Complete logged configuration diff and provenance](resolved-startup-diff.json) · [Archived Q1](../../../"+old+")","",
      "Both launches used the official FP8 revision `"+plan["identity"]["revision"]+"`, Model Runner V2, FULL_AND_PIECEWISE, decoder prefill captures of 1/2/4/8 tokens and decode captures of 1/2/3/4 requests. They requested the same 768 MiB BF16 KV pool, 1,152-token context, 64-token output cap, caching policy, async scheduling, image settings and prompt. Q1 recorded 85 blocks of 64 positions in LBNHC layout. [Frozen plan](plan.json) · [Q1 worker](runs/"+q+"/worker.json) · [E1 launch](runs/"+e+"/launch.json)","",
      "## 3. Execution evidence","",
      f"The runner passed two maximum-feature dummy image items into its encoder. The log records `Qwen3_VisionPatchEmbed` entering torch.compile and {e_transform:.2f} s of Dynamo bytecode transformation. At `vllm/compilation/piecewise_backend.py:143`, the endpoint assertion raised `AssertionError` before the backend could substitute its encoder-specific upper bound of 2³¹−1. The stack stops in patch embedding, before the vision blocks. Neither supported class has verified compiled execution on a real E1 page. [Line-numbered startup evidence](analysis/startup-blocker.json) · [Exact pinned source and worker assignment](source/failure-path.json)","",
      f"Q1’s native state identified one patch embed and {info['vision_depth']} vision blocks with compilation disabled. Encoder CUDA graphs were off in both engine logs. Q1 had no encoder graph manager. FlashAttention vision and DeepGEMM FP8 language linears were selected during E1 loading. Q1’s worker records unquantized vision linears and an unquantized output head. E1 exited before the corresponding full parameter and kernel inventory. [Q1 vision identity](runs/{q}/vision-identity.json) · [Q1 compiler state](runs/{q}/compiler-before.json) · [E1 engine configuration](analysis/{e}-engine-init.json)","",
      "## 4. Unprofiled serving and quality","",
      "| Development at C=4 | Q1 | E1 |","|---|---:|---|",
      f"| Attempted / planned pages | {x['attempted']} / {x['expected']} | 0 / 20 |",
      f"| Completed / failures / caps | {x['completed']} / {x['failures']} / {x['truncations']} | Startup stopped |",
      f"| Completed answers/s | {x['completed_per_s']:.3f} | Unmeasured |",
      f"| Answer-ready p50 / p95, ms | {1000*x['p50_ready_s']:.1f} / {1000*x['p95_ready_s']:.1f} | Unmeasured |",
      f"| First-content p50 / p95, ms | {1000*x['p50_first_s']:.1f} / {1000*x['p95_first_s']:.1f} | Unmeasured |",
      f"| HTTP completion p50 / p95, ms | {1000*x['p50_http_s']:.1f} / {1000*x['p95_http_s']:.1f} | Unmeasured |",
      f"| Prompt / output tokens | {x['prompt_tokens']:,} / {x['output_tokens']} | Unmeasured |",
      f"| Failure-inclusive ANLS / exact match | {x['outcome_anls']:.4f} / {x['outcome_em']:.4f} | Unscored |","",
      f"Q1’s makespan was {x['makespan_s']:.4f} s, from first streaming submission through the last validated answer. The 12 warmup requests were outside that window. E1 stopped before its warmups. The development quality comparison and the three confirmation pairs were therefore unavailable, including their p95 differences, throughput ratios and document-bootstrap intervals. [Raw Q1 requests and streams](runs/{q}/measured/) · [Page scores](runs/{q}/scores.jsonl) · [Regenerated run metrics](analysis/per-run.csv)","",
      "## 5. Matched development profiles","",
      f"The gate stopped collection at job two, before either diagnostic profiler started. There is no matched encoder/non-encoder activity figure or profiling perturbation estimate. In the unprofiled Q1 run, server histogram deltas over 20 requests give mean render {m['request_render_duration']['mean_ms']:.1f} ms, queue {m['request_queue_time']['mean_ms']:.3f} ms, prefill {m['request_prefill_time']['mean_ms']:.1f} ms and decode {m['request_decode_time']['mean_ms']:.1f} ms. These request intervals can overlap. [Metric boundaries and counts](analysis/activity.csv) · [Gate and unstarted jobs](development-gate.json)","",
      "## 6. Startup, compilation and memory","",
      f"Q1 reached readiness in {z['startup_s']:.2f} s, including {z['capture_s']:.2f} s of decoder graph capture. Its three warmup passes took {z['warmup_s']:.2f} s. Q1 loaded cached AOT and compiled artifacts, had zero native encoder compile time and showed no measured compiler-counter, guard-failure or module-state change. The worker ended with {z['worker_allocated_end_mib']:,.1f} MiB allocated and {z['worker_reserved_end_mib']:,.0f} MiB reserved. The allocator peaked at {z['worker_peak_mib']:,.1f} MiB through the run. Whole-device serving samples peaked at {z['device_sample_peak_mib']:,.0f} MiB, including the desktop. [Startup](runs/{q}/startup.json) · [Compiler and memory audit](analysis/{q}/inspection.json) · [Device samples](runs/{q}/gpu.csv)","",
      f"E1 passed admission with {adm['free_bytes']/2**20:,.0f} MiB free. The loader reported {weights:.2f} GiB and {load:.2f} s for model loading. The {e_transform:.2f} s patch-transform message measures one compiler stage. E1 never reached a healthy startup, completed compilation, decoder capture or timed serving. Incremental startup cost and peak serving memory cannot be estimated. The process group exited with code 1. [Admission](runs/{e}/admission.json) · [Startup messages](analysis/startup-blocker.json) · [Owned cleanup](runs/{e}/cleanup.json)","",
      "## 7. Scope","","This is a feasibility result for vLLM 0.34.0 at wheel commit `62d4bc3c7`, PyTorch 2.14.0 with CUDA 13.0, the archived Q1 worker policy, and a desktop-shared RTX 5090 under WSL2. The 20 English development pages and the planned fixed set of 200 previously evaluated pages from 171 documents stayed frozen. WSL process attribution can be incomplete. The assertion establishes a configuration incompatibility in this comparison. It gives no estimate of encoder-compilation performance on a compatible configuration. [Environment and source hashes](environment.json) · [Input, tensor and token hashes](inputs.jsonl)","",
      "## 8. Reproduction","","From the repository root in WSL, regenerate the report and check preservation against the saved campaign.","","```bash","source ~/.venvs/docvqa-runtime-034/bin/activate",f"python -m encoder_compile report {campaign.name}",f"python -m encoder_compile verify {campaign.name}","```","",
      "The collection commands below create a separate campaign. Confirmation requires a passing development seal.","","```bash",'campaign_id=$(python -m encoder_compile preflight | tee /dev/stderr | tail -n 1)','python -m encoder_compile development "$campaign_id" && python -m encoder_compile confirmation "$campaign_id"','python -m encoder_compile report "$campaign_id"','python -m encoder_compile verify "$campaign_id"','```',"",
      "[Protocol and scoring tests](protocol-tests.txt) · [Offline regeneration and evidence checks](verification.json) · [Archive preservation](preservation.json) · [GPU after cleanup](gpu-after.json)"]
    atomic(campaign/"REPORT.md",("\n".join(lines)+"\n").encode())


def render(campaign,plan,s,results,profs,dev):
    ql=s["quality"]
    pairs=s["pairs"]
    l=["# Native vision-encoder compilation on DocVQA","",f"## 1. Decision","",f"**{s['decision']}.**"]
    if ql:
        l[-1]+=f" E1 finished faster in {s['faster_pairs']} of three pairs. Its geometric-mean throughput change was {(s['paired_geomean']-1)*100:+.2f}%. The pooled quality guardrail {'passed' if ql['passed'] else 'failed'}. [Paired results](analysis/comparison.json)"
    else:
        l[-1]+=f" The campaign retained {s['measured_processes']} measured processes and {s['measured_requests']} measured requests. The fixed-set E1 performance and quality effects remain unmeasured."
        if (campaign/"development-gate.json").exists():
            g=read(campaign/"development-gate.json")
            l+=["","The development checks that failed were "+", ".join(k for k,v in g["checks"].items() if not v)+". [Development gate](development-gate.json)"]
        for b in s["blocked_jobs"]:
            l+=["",f"The {b['arm']} process stopped during development. [Outcome](runs/{b['id']}/outcome.json) · [Server log](runs/{b['id']}/server.log)"]
    l+=["","## 2. Comparison","","The candidate adds `compile_mm_encoder=true` to the complete archived Q1 launch. Q1 resolves the omitted flag to false. Both use the same official FP8 checkpoint, Model Runner V2, BF16 vision and KV, and a 768 MiB KV pool. The decoder uses FULL_AND_PIECEWISE, prefill sizes 1/2/4/8, decode request sizes 1/2/3/4 and compile endpoint 8,192. The scheduler budget is 2,048 tokens, with four sequences, a 1,152-token context and a 64-token output cap. [Requested diff](requested-diff.json) · [Frozen controls](plan.json) · [Archived Q1](../../../"+plan["archived_resolved"]+")"]
    links=["["+p.stem+"]("+p.name+")" for p in sorted(campaign.glob("resolved-*-diff.json"))]
    if links:
        l+=[""," · ".join(links)]
    l+=["","## 3. Compiled vision execution",""]
    if profs:
        l+=["Column counts come from completed calls inside the native encoder and batch scopes, with a CUDA kernel tied to the call by CUPTI launch correlation.","","| Arm | Supported submodule | Executing instances | Verified / observed calls | Scoped kernels | Native branches |","|---|---|---:|---:|---:|---|"]
        for arm in ("Q1","E1"):
            if arm not in profs:
                continue
            r=profs[arm]
            for cls,v in r["vision"]["classes"].items():
                l.append(f"| {arm} | {cls} | {v['modules']} | {v['verified']} / {v['calls']} | {v['kernels']} | {', '.join(v['branches'])} |")
            l.append("")
        l+=["The worker observed the callable selected after the native bypass checks. The call ledger records batch ID, module, source line, branch and launched kernels. Mergers, input preparation and other outer vision work lie outside these decorated submodules. [Pinned implementation hashes](environment.json)"]
        for arm,r in sorted(profs.items()):
            j=r["job"]["id"]
            l+=["",f"{arm} evidence includes the [call ledger](analysis/{j}/vision-calls.csv), [compiler logs](analysis/{j}/compiler-log-excerpts.txt), [per-instance state and completed calls](runs/{j}/compiler-after.json), [backend and parameter dtypes](runs/{j}/vision-identity.json), [worker kernels and KV](runs/{j}/worker.json) and [original traces](runs/{j}/traces/)."]
    else:
        l+=["A matched pair of real-request vision-call traces is unavailable. Startup compiler records alone cannot establish execution on development requests."]
    l+=["","## 4. Unprofiled serving and quality",""]
    if pairs:
        l+=["The two values in each arm column are completed answers/s and p95 answer-ready milliseconds. Latency changes are E1 minus Q1.","",
            "| Pair | Q1 | E1 | Throughput ratio | Ready Δ p50 / p95 ms | First-content Δ p50 / p95 ms | HTTP Δ p50 / p95 ms | Output tokens Q1 / E1 | Δ ANLS / EM |","|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for p in pairs:
            x,y,d=p["Q1"],p["E1"],p["delta"]
            l.append(f"| {p['pair']} | {x['completed_per_s']:.3f} / {1000*x['p95_ready_s']:.1f} | {y['completed_per_s']:.3f} / {1000*y['p95_ready_s']:.1f} | {p['ratio']:.4f} | {d['p50_ready_ms']:+.1f} / {d['p95_ready_ms']:+.1f} | {d['p50_first_ms']:+.1f} / {d['p95_first_ms']:+.1f} | {d['p50_http_ms']:+.1f} / {d['p95_http_ms']:+.1f} | {x['output_tokens']} / {y['output_tokens']} | {d['outcome_anls']:+.4f} / {d['outcome_em']:+.4f} |")
        l+=["","![Paired throughput and answer-ready latency](analysis/paired-serving.png)"]
    if ql:
        def interval(v):
            return f"[{v[0]:+.5f}, {v[1]:+.5f}]"
        q,e=(ql["pooled"][a] for a in ("Q1","E1"))
        l+=["",f"Across 200 pages, failure-inclusive ANLS changed by {ql['mean_delta_anls']:+.5f} (95% CI {interval(ql['anls_ci95'])}) and exact match by {ql['mean_delta_em']:+.5f} (95% CI {interval(ql['em_ci95'])}). Q1/E1 failures were {q['failures']}/{e['failures']} and caps were {q['truncations']}/{e['truncations']}. The point rule allows 0.01 absolute loss on each score and zero additional failures or caps, with repository tolerance 1e-12. The bootstrap averages repetitions per page and resamples 171 documents with replacement over 2,000 draws, seed 20261123, retaining every page of sampled documents. The intervals quantify uncertainty separately from the point guardrail. [Page differences](analysis/paired-pages.jsonl) · [Quality intervals](analysis/paired-quality.png)"]
    else:
        l+=["The three-pair throughput ratio and document-bootstrap intervals require six confirmation processes."]
    if results:
        l+=["","[Per-run expected, attempted and completed counts, first-content/HTTP/answer-ready percentiles, token totals, failures, caps and durations](analysis/per-run.csv)"]
    l+=["","## 5. Matched development profiles",""]
    if len(profs)==2:
        l+=["All device columns below are milliseconds. The kernel columns sum durations. The encoder stream column sums CUDA-event intervals around the encoder entry and exit, including input transfers and intervening gaps.","",
            "| Arm | Vision matrix | Attention | Named fused | Other vision | Total vision kernels | Non-encoder forward | Encoder stream | GPU copies | Device union | Worker gaps | Export s |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in ("Q1","E1"):
            r=profs[arm]; t=r["trace"]; k=r["encoder_kernel_ms"]; a=t["worker_summed_ms"]
            vals=[k.get(x,0) for x in ("matrix","attention","named fused Triton kernels","other")]+[a["encoder kernels"],a["nonencoder forward kernels"],sum(r["encoder_stream_event_ms"]),a.get("gpu_memcpy",0),t["device_union_ms"],t["no_recorded_device_activity_ms"],r["profiler_export_s"]]
            l.append("| "+arm+" | "+" | ".join(f"{v:.2f}" for v in vals)+" |")
        l+=["","![Matched summed kernel durations](analysis/device-activity.png)","","The profiler exports rank-zero CPU/CUDA and frontend CPU traces. Kernel attribution uses the host launch inside a worker scope. Device union spans all recorded worker streams between first and last activity. Unrecorded worker gaps can contain desktop or other activity. Mixed batches and overlapping request lifetimes limit per-request attribution. Render is the server's request-render interval. [Server histogram means, copy bytes and batch counts](analysis/activity.csv)"]
        for arm,c in sorted(s["perturbation"].items()):
            l+=["",f"{arm} delivered {c['off_rps']:.3f} answers/s unprofiled and {c['on_rps']:.3f} profiled on development ({c['on_over_off_rps']:.3f}×). Profiled p95 changed by {c['on_minus_off_p95_ms']:+.1f} ms. One companion per arm gives a gross perturbation check."]
    else:
        l+=["Matched worker CUDA activity could not be compared."]
    if dev:
        l+=["","| Development, C=4 | Completed / expected | Prompt / output tokens | ANLS | Exact match | Fail / cap |","|---|---:|---:|---:|---:|---:|"]
        for r in results:
            if not r["job"]["pair"]:
                j=r["job"]; a=r["summary"]
                l.append(f"| {j['arm']} {'profiled' if j['profile'] else 'unprofiled'} | {a['completed']} / {a['expected']} | {a['prompt_tokens']} / {a['output_tokens']} | {a['outcome_anls']:.5f} | {a['outcome_em']:.5f} | {a['failures']} / {a['truncations']} |")
        l+=["","One additional exact-match error among 20 pages costs five percentage points. The development quality gate uses the original point-estimate thresholds."]
    l+=["","## 6. Startup, compilation and memory",""]
    if results:
        l+=["Startup spans process creation through the healthy, identity-checked server. It includes native compilation or cache loading and decoder graph capture. Warmup is separate. Worker numbers use the PyTorch allocator. Device peak comes from 250 ms whole-device samples during serving.","",
            "| Job | Startup s | Encoder compiler s at warm boundary | Capture s | Warmup s | Worker peak MiB | Worker reserved at end MiB | Device peak MiB | Warmed serving |","|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for r in results:
            j=r["job"]; z=r["resources"]
            l.append(f"| [{j['id'][:9]}](analysis/{j['id']}/inspection.json) | {z['startup_s']:.2f} | {z['encoder_compile_s_after_warm']:.3f} | {z['capture_s']:.2f} | {z['warmup_s']:.2f} | {z['worker_peak_mib']:.0f} | {z['worker_reserved_end_mib']:.0f} | {z['device_sample_peak_mib']:.0f} | {'yes' if r['steady'] else 'measurement saw compiler activity'} |")
        l+=["","Each run links to compiler counters, startup and warm-boundary cache states, allocated/reserved/peak bytes and trace notices. Native caches remained in place. Fresh compilation and cached startup describe different cache states."]
    l+=["","## 7. Scope","","The 20 development pages and 200 previously evaluated English pages use frozen canonical requests. Confirmation pairs share the same archived seeded order, four concurrent clients, and a fresh server per arm. Throughput divides completed answers by first submission through last terminal outcome. Answer-ready latency ends at client answer validation. All effective input hashes, caps and processor grids are retained. The RTX 5090 shares the active desktop under WSL2. Process-level attribution can be incomplete and desktop variation enters the timing and memory observations. [Frozen inputs](inputs.jsonl) · [Environment](environment.json)","","## 8. Reproduction","",f"From the repository root in the pinned WSL environment, the collection and offline commands are","","```bash","source ~/.venvs/docvqa-runtime-034/bin/activate","python -m encoder_compile preflight","# Use the new campaign ID printed by preflight for a fresh collection.",'python -m encoder_compile development "$campaign_id"','python -m encoder_compile confirmation "$campaign_id"',"# Regenerate and check this saved campaign offline.",f"python -m encoder_compile report {campaign.name}",f"python -m encoder_compile verify {campaign.name}","```","","[Plan seal](plan-seal.json) · [Verification](verification.json) · [Archive preservation](preservation.json)"]
    atomic(campaign/"REPORT.md",("\n".join(l)+"\n").encode())


def verify_campaign(campaign,plan):
    tests=campaign/"protocol-tests.txt"
    if not tests.exists():
        with tests.open("x") as logfile:
            subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],cwd=ROOT,stdout=logfile,stderr=subprocess.STDOUT,check=True)
    before=read(campaign/"preservation-before.json")
    after=inventory()
    differences={k:[p for p in sorted(v.keys()|after[k].keys()) if v.get(p)!=after[k].get(p)] for k,v in before.items()}
    preserve={"passed":before==after,"files":sum(len(v) for v in before.values()),"changes":differences,
              "before_sha256":digest(encode(before)),"after_sha256":digest(encode(after))}
    write(campaign/"preservation.json",preserve)
    def derived():
        paths=list((campaign/"analysis").rglob("*"))+[campaign/"REPORT.md",campaign/"development-gate.json"]+list(campaign.glob("resolved-*-diff.json"))
        return {rel(p):file_hash(p) for p in sorted(paths) if p.is_file()}
    old=derived()
    summary=report(campaign,plan)
    new=derived()
    raw={rel(p):file_hash(p) for p in sorted((campaign/"runs").rglob("*")) if p.is_file()}
    write(campaign/"run-evidence-sha256.json",raw)
    checks={"historical_preservation":preserve["passed"],"offline_regeneration":old==new,
            "sealed_plan":file_hash(campaign/"plan.json")==read(campaign/"plan-seal.json")["sha256"],
            "fixed_inputs":file_hash(campaign/"inputs.jsonl")==plan["input_sha256"],
            "raw_run_evidence":len(raw)>0,"verified_workload":verify_inputs()==plan["workload"],
            "frozen_request_bodies":all(file_hash(ROOT/r["request_path"])==r["request_sha256"] for r in rows(campaign/"inputs.jsonl")),
            "all_measured_audits":all(all(read(p)["checks"].values()) for p in (campaign/"analysis").glob("*/inspection.json")),
            "environment_seal":file_hash(campaign/"environment.json")==plan["env_sha256"],
            "protocol_tests":tests.read_text().strip().endswith("OK"),
            "frozen_collection_source":all(file_hash(campaign/"source/frozen"/n)==sha for n,sha in plan["collector_sha256"].items())}
    if summary["quality"]:
        checks.update(all_ten_jobs=summary["measured_processes"]==10,all_scheduled_requests=summary["measured_requests"]==1280,
                      gated_confirmation=read(campaign/"freeze.json")["gate_sha256"]==file_hash(campaign/"development-gate.json"),
                      actual_resolved_controls=all(p["control_pass"] for p in summary["pairs"]))
    else:
        checks["development_stop_recorded"]=bool(summary["blocked_jobs"] or (campaign/"development-gate.json").is_file())
        if (campaign/"analysis/startup-blocker.json").exists():
            stop=read(campaign/"analysis/startup-blocker.json")
            g=read(campaign/"development-gate.json")
            configs=read(campaign/"resolved-startup-diff.json")
            checks.update(observed_native_blocker=stop["config_audit_passed"] and configs["passed"] and not g["passed"],
                          prescribed_stop=stop["attempted_processes"]==2 and len(g["unstarted_jobs"])==8 and not (campaign/"freeze.json").exists(),
                          observed_denominators=summary["measured_requests"]==20 and stop["E1_client_requests_attempted"]==0,
                          no_unmeasured_pairs=summary["quality"] is None and not summary["pairs"] and not list((campaign/"analysis").glob("*.png")))
            for name,record in read(campaign/"source/failure-path.json").items():
                source=Path(record["source"])
                lines=source.read_text().splitlines()
                checks["source "+name]=(file_hash(source)==record["sha256"] and
                      all("\n".join(lines[r["first_line"]-1:r["last_line"]])==r["text"] for r in record["excerpts"]))
    source_files={rel(p):file_hash(p) for p in sorted((ROOT/"encoder_compile").glob("*.py"))}
    handoff=ROOT/"CODEX_HANDOFF_ENCODER_COMPILATION (1).md"
    write(campaign/"verification.json",{"passed":all(checks.values()),"checks":checks,"evidence_files":len(raw),"derived_sha256":new,
          "handoff_sha256":file_hash(handoff),"campaign_code_sha256":source_files,
          "protocol_tests_sha256":file_hash(campaign/"protocol-tests.txt") if (campaign/"protocol-tests.txt").is_file() else None,
          "nonreproducible":sorted(k for k in old.keys()|new.keys() if old.get(k)!=new.get(k))})
    if not all(checks.values()):
        raise ValueError("Verification failed; inspect verification.json")
