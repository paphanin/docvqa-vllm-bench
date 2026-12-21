"""Paired outcomes, uncertainty and figures for the two explicitly named arms."""
import re
from statistics import geometric_mean

from bench.files import digest, encode, file_hash, read, rows, write
from bench.study import gate
from encoder_compile.report import quality_result
from matched_profile.analysis import activity_rows
from matched_profile.timeline import save_csv
from .analysis import config_audit, inspect
from .policy import ARMS, E, Q


def pair(campaign,plan,n,left,right):
    audit=config_audit(campaign,plan,left["job"],right["job"])
    write(campaign/f"resolved-pair-{n}-diff.json",audit)
    x,y=left["summary"],right["summary"]
    delta={f"{k[:-2]}_ms":1000*(y[k]-x[k]) for k in x if k.startswith(("p50_","p95_"))}
    for k in ("outcome_anls","outcome_em","output_tokens","prompt_tokens","failures","truncations"):
        delta[k]=y[k]-x[k]
    resource={k:right["resources"][k]-v for k,v in left["resources"].items() if v is not None and right["resources"][k] is not None}
    assert left["job"]["order_sha256"]==right["job"]["order_sha256"]
    return {"pair":n,Q:x,E:y,"run_ids":{Q:left["job"]["id"],E:right["job"]["id"]},
            "ratio":y["completed_per_s"]/x["completed_per_s"],"delta":delta,"resource_delta":resource,
            "controls":audit["passed"],"warmed":left["steady"] and right["steady"],"quality_diagnostic":gate(x,y,plan["guardrail"])}


def aggregate(campaign,plan):
    dest=campaign/"analysis"
    dest.mkdir(exist_ok=True)
    results=[]
    blocked=[]
    for j in plan["jobs"]:
        path=campaign/"runs"/j["id"]
        if (path/"outcome.json").is_file():
            outcome=read(path/"outcome.json")
            if outcome["state"]=="measured":
                results.append(inspect(campaign,plan,j))
            else:
                blocked.append({**j,**outcome})
    per_run=[]
    activity=[]
    lifecycle={}
    audit={}
    epoch_ends=[]
    engine_ids=[]
    env=read(campaign/"environment.json")
    for r in results:
        job=r["job"]
        path=campaign/"runs"/job["id"]
        boundaries=read(path/"boundaries.json")
        records=rows(path/"measured/requests.jsonl")
        process=read(path/"startup.json")
        proc_env=read(path/"environment.json")
        warm=[read(path/"compiler-startup.json"),*[t["compiler"] for t in read(path/"warmup-boundaries.json")],read(path/"compiler-before.json"),read(path/"compiler-after.json")]
        window_tags=("startup","warmup_C1","warmup_C2","warmup_C4","before_measured","after_measured")
        lifecycle[job["id"]]={"module_states":r["cache_state"],
            "boundary_stats":{tag:{"counters":rec["stats"],"encoder_s":rec["encoder_compile_seconds"],"decoder_s":rec["decoder_compile_seconds"]} for tag,rec in zip(window_tags,warm,strict=True)},
            "measured_delta":r["compiler_counter_diff"],"timed_log_notices":r["timed_log_notices"],
            "native_logged_ranges":[{"line":n,"text":line.decode(errors="replace").strip()} for n,line in enumerate((path/"server.log").read_bytes().split(b"\n"),1) if
                re.search(rb"\[(?:backbone|Qwen3_Vision(?:PatchEmbed|Block))\].*compile range \([0-9]+, [0-9]+\)",line)]}
        primary={k:warm[0]["stats"]["vllm"][k] for k in ("num_aot_compiles","num_aot_artifacts_loaded","num_backend_compilations","num_inductor_compiles")}
        per_run.append({**job,**r["summary"],**r["resources"],**primary,"warmed_serving":r["steady"],"audited":all(r["checks"].values())})
        start=min(x["t_submit"] for x in records)
        end=max(x["t_ready"] or x["t_failure"] for x in records)
        anchor=boundaries["before_replay"]
        offset=anchor["realtime_ns"]-anchor["monotonic_ns"]
        epoch_ends.append((start+offset,end+offset))
        engine_id=read(path/"final-worker-config.json")["instance_id"]
        engine_ids.append(engine_id)
        trace_prompt=sum(v["context_tokens"] for v in r["trace"]["phase_counts"].values()) if job["profile"] else None
        checks={"ordered_bodies_and_usage":r["checks"]["inputs"] and r["checks"]["order"],
                "clocks_and_wire":r["checks"]["clock"] and r["checks"]["wire"],
                "real_clock_bracket":boundaries["before_replay"]["monotonic_ns"]<=start<=end<=boundaries["after_replay_and_buffered_writes"]["monotonic_ns"],
                "identical_pinned_stack":file_hash(path/"packages.txt")==plan["packages_sha256"] and proc_env["kernel"]==env["kernel"] and proc_env["code"]["sha256"]==plan["benchmark_source_sha256"],
                "server_profile_mode":r["checks"]["profiler_policy"],"warmups":r["checks"]["warmups"],"owned_cleanup":r["checks"]["fresh_owned_cleanup"],
                "scheduled_prefill_tokens":trace_prompt is None or trace_prompt==r["summary"]["prompt_tokens"],
                "mode_provenance":r["checks"]["pre_model_and_final_policy"]}
        audit[job["id"]]={"checks":checks,"process_group":process["process_group"],"engine_instance_id":engine_id,"order_sha256":job["order_sha256"],
                "order_and_bodies_sha256":digest(encode([(x["sample_id"],x["request_sha256"],x["prompt_tokens"]) for x in records])),
                "actual_client_window_monotonic_ns":[start,end],"observed_server_grids":len(r["observed_grids"]),
                "noncompleted_durations_s":[{"sample_id":x["sample_id"],"status":x["status"],"seconds":(x["t_failure"]-x["t_submit"])/1e9}
                                            for x in records if x["t_failure"] is not None],
                "scheduled_prefill_tokens":trace_prompt,"passed":all(checks.values())}
        if not job["pair"]:
            activity+=activity_rows({**r,"run":job["id"],"condition":job["arm"],"profile":job["profile"]})
    if per_run:
        save_csv(dest/"per-run.csv",per_run)
    if activity:
        save_csv(dest/"activity.csv",activity)
    evaluation={(r["job"]["pair"],r["job"]["arm"]):r for r in results if r["job"]["pair"]}
    pairs=[pair(campaign,plan,n,evaluation[n,Q],evaluation[n,E]) for n in (1,2,3) if all((n,a) in evaluation for a in ARMS)]
    same_input={str(p["pair"]):len({audit[p["run_ids"][a]]["order_and_bodies_sha256"] for a in ARMS})==1 for p in pairs}
    dev_sha={audit[r["job"]["id"]]["order_and_bodies_sha256"] for r in results if not r["job"]["pair"]}
    pairing_checks={"each_run":all(x["passed"] for x in audit.values()),"shared_development_inputs":len(dev_sha)<=1,
                    "paired_confirmation_inputs":all(same_input.values()),"distinct_engine_instances":len(set(engine_ids))==len(engine_ids),
                    "chronological_plan_order":all(a[1]<b[0] for a,b in zip(epoch_ends,epoch_ends[1:]))}
    write(dest/"pairing-audit.json",{"passed":all(pairing_checks.values()),"checks":pairing_checks,"same_input_by_pair":same_input,"runs":audit})
    write(dest/"compiler-lifecycle.json",lifecycle)
    profs={r["job"]["arm"]:r for r in results if r["job"]["profile"]}
    companions={r["job"]["arm"]:r for r in results if not r["job"]["pair"] and not r["job"]["profile"]}
    prof_effect={}
    for a,r in profs.items():
        if a in companions:
            x,y=companions[a]["summary"],r["summary"]
            prof_effect[a]={"off_completed_per_s":x["completed_per_s"],"on_completed_per_s":y["completed_per_s"],
                            "on_over_off":y["completed_per_s"]/x["completed_per_s"],"p95_delta_ms":1000*(y["p95_ready_s"]-x["p95_ready_s"])}
    quality=None
    if len(pairs)==3:
        # The established pooled/page-bootstrap calculator uses Q1/E1 keys internally.
        roles={(i,role):evaluation[i,a] for i in (1,2,3) for role,a in zip(("Q1","E1"),ARMS)}
        quality=quality_result(campaign,plan,roles)
        quality["pooled"]={a:quality["pooled"][role] for a,role in zip(ARMS,("Q1","E1"))}
    ratios=[p["ratio"] for p in pairs]
    gmean=geometric_mean(ratios) if ratios else None
    faster=sum(x>1 for x in ratios)
    if not quality:
        decision="Development gate stopped the comparison" if not pairs else "Incomplete paired confirmation"
    elif not all(p["controls"] for p in pairs) or not all(all(r["checks"].values()) for r in results):
        decision="Comparison controls or measurement checks failed"
    elif not all(p["warmed"] for p in pairs):
        decision="Warmed-serving condition unmet"
    elif not quality["passed"]:
        decision="Quality guardrail failed"
    elif faster==3 and all(p["delta"]["p95_ready_ms"]<0 for p in pairs):
        decision="Encoder compilation improved throughput and p95 in all three compatible pairs"
    elif faster==3:
        decision="Encoder compilation improved throughput in all three compatible pairs, with a latency tradeoff"
    elif faster==0:
        decision="Encoder compilation reduced throughput in all three compatible pairs"
    else:
        decision="Throughput results were mixed across the three compatible pairs"
    result={"decision":decision,"comparison":f"{E} versus {Q}","historical_incumbent":"Q1 at endpoint 8192. No bridge was measured.",
            "paired_geomean":gmean,"faster_pairs":faster,"pairs":pairs,"quality":quality,"profile_perturbation":prof_effect,
            "blocked":blocked,"measured_processes":len(results),"measured_requests":sum(r["summary"]["attempted"] for r in results)}
    if pairs:
        save_csv(dest/"paired-comparisons.csv",[{"pair":p["pair"],"E1_C2048_over_Q1_C2048":p["ratio"],**p["delta"],**p["resource_delta"],
                  "controls_pass":p["controls"],"warmed_serving":p["warmed"],"per_pair_quality_diagnostic":p["quality_diagnostic"]} for p in pairs])
    write(dest/"comparison.json",result)
    return result,results,profs


def figures(campaign,s,profs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest=campaign/"analysis"
    colors=["#235b79","#aa522f","#47775b"]
    if s["pairs"]:
        fig,axes=plt.subplots(1,2,figsize=(8.2,3.5),layout="constrained")
        for ax,metric,scale,label in zip(axes,("completed_per_s","p95_ready_s"),(1,1000),("Completed answers/s","p95 answer-ready latency (ms)")):
            for p,color in zip(s["pairs"],colors):
                ax.plot([0,1],[p[a][metric]*scale for a in ARMS],marker="o",color=color,label=f"Pair {p['pair']}")
            ax.set(xticks=[0,1],xticklabels=ARMS,xlim=(-.22,1.22),ylabel=label)
            ax.grid(axis="y",alpha=.25)
        axes[0].legend(frameon=False,fontsize=8)
        fig.savefig(dest/"paired-serving.png",dpi=170)
        plt.close(fig)
    if len(profs)==2:
        fig,ax=plt.subplots(figsize=(8.2,3.6),layout="constrained")
        for i,(a,color) in enumerate(zip(ARMS,colors)):
            r=profs[a]
            v=[r["encoder_kernel_ms"].get(k,0) for k in ("matrix","attention","named fused Triton kernels","other")]
            v.append(r["trace"]["worker_summed_ms"]["nonencoder forward kernels"])
            ax.bar([j+(i-.5)*.37 for j in range(5)],v,.37,color=color,label=a)
        ax.set(xticks=range(5),xticklabels=["Vision\nmatrix","Vision\nattention","Vision\nnamed fused","Vision\nother","Non-encoder\nforward"],ylabel="Summed CUDA kernel duration (ms)")
        ax.legend(frameon=False)
        ax.grid(axis="y",alpha=.25)
        fig.savefig(dest/"device-activity.png",dpi=170)
        plt.close(fig)
    if s["quality"]:
        q=s["quality"]
        fig,ax=plt.subplots(figsize=(6.5,2.6),layout="constrained")
        for i,k in enumerate(("anls","em")):
            ax.hlines(i,*q[k+"_ci95"],color=colors[0],lw=2)
            ax.scatter(q["mean_delta_"+k],i,color=colors[0])
        ax.axvline(0,color="0.5",lw=1)
        ax.axvline(-.01,color=colors[1],ls="--",label="Point loss tolerance")
        ax.set(yticks=[0,1],yticklabels=["ANLS","Exact match"],ylim=(-.6,1.6),xlabel="E1-C2048 minus Q1-C2048 (95% document bootstrap)")
        ax.legend(frameon=False,fontsize=8)
        fig.savefig(dest/"paired-quality.png",dpi=170)
        plt.close(fig)
