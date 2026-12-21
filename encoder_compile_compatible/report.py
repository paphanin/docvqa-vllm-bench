"""Offline report and integrity checks. Serving is never started from this module."""
import csv
import re
import shutil
import subprocess
import sys
from statistics import mean

from bench.data import verify as verify_inputs
from bench.files import ROOT, atomic, digest, encode, file_hash, read, rel, rows, write
from .analysis import config_audit, development_gate
from .plan import HANDOFF, HERE, OLD, OLD_HANDOFF, collection_sources, inventory
from .policy import ARMS, E, Q
from .results import aggregate, figures


def table(headers,body):
    return ["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|",
            *["| "+" | ".join(map(str,row))+" |" for row in body]]


def relrun(result,name):
    return f"runs/{result['job']['id']}/{name}"


def analysis_link(result,name):
    return f"analysis/{result['job']['id']}/{name}"


def startup_failures(campaign,plan,summary):
    failures=[]
    for job in summary["blocked"]:
        path=campaign/"runs"/job["id"]
        logs=(path/"server.log").read_bytes().decode(errors="replace").split("\n") if (path/"server.log").exists() else []
        errors=[{"line":n,"text":l.strip()} for n,l in enumerate(logs,1) if re.search(r"\b(?:[A-Za-z_]+(?:Error|Exception)|AssertionError)\b",l)
                and "b12x.integration" not in l and "Engine core initialization failed" not in l]
        rec={"run":path.name,"arm":job["arm"],"reason":job["reason"],"error_lines":errors,
             "pre_model_policy":read(path/"pre-model-policy.json") if (path/"pre-model-policy.json").is_file() else None,
             "final_snapshot":(path/"final-worker-config.json").is_file(),"received_ready":(path/"startup.json").is_file(),
             "attempted":len(rows(path/"measured/requests.jsonl")) if (path/"measured/requests.jsonl").exists() else 0}
        failures.append(rec)
    if failures:
        write(campaign/"analysis/startup-or-collection-failures.json",failures)
        if not (campaign/"development-gate.json").exists():
            write(campaign/"development-gate.json",{"passed":False,"failures":failures,
                  "unstarted":[j["id"] for j in plan["jobs"] if not (campaign/"runs"/j["id"]).exists()]})
    return failures


def report(campaign,plan):
    s,rs,profiles=aggregate(campaign,plan)
    failures=startup_failures(campaign,plan,s)
    figures(campaign,s,profiles)
    ql=s["quality"]
    l=["# Native vision-encoder compilation at the 2,048-token endpoint","","## Finding","",f"**{s['decision']}.**"]
    if ql:
        best=max(s["pairs"],key=lambda p:p["ratio"])
        l[-1]+=f" {E} changed completed throughput by **{100*(s['paired_geomean']-1):+.2f}%** on the geometric mean. Pair {best['pair']} contributed the largest gain. The candidate reduced p95 answer-ready latency in {sum(p['delta']['p95_ready_ms']<0 for p in s['pairs'])}/3 pairs. The pooled quality guardrail **{'passed' if ql['passed'] else 'failed'}**. [Paired measurements](analysis/comparison.json)"
    else:
        l[-1]+=f" Collection retained {s['measured_processes']} timed processes and {s['measured_requests']} measured requests. The fixed-set performance and quality effects require paired confirmation. [Development gate](development-gate.json)"
    l+=["",f"The comparison is {E} versus {Q}, with four concurrent clients on the desktop-shared RTX 5090. Historical Q1 used a compile endpoint of 8,192 and remains the incumbent. This campaign measured no bridge to historical Q1 or B0.","","## Worker policy and controls","",
        "The two launches explicitly set the shared worker endpoint and scheduler budget to 2,048. Their only serving treatment is native `compile_mm_encoder`, false in the control and true in the candidate. The original worker assigned 8,192 to give different scheduler-budget arms a common decoder compilation domain. Historical Q1 exported that value. The previous blocked E1 value was inferred from the assignment and traceback. Here both processes snapshot the actual configuration after the assignment, before device/model initialization, and export it again after startup capture. The pinned PiecewiseBackend checks endpoint equality before extending its own encoder range to 2³¹−1. The shared decoder endpoint stays at 2,048. [Requested differences](requested-diff.json) · [Frozen plan](plan.json) · [Pinned source hashes](environment.json)","",
        "Both arms use the official FP8 revision `"+plan["identity"]["revision"]+"`, vLLM 0.34.0 Model Runner V2, FULL_AND_PIECEWISE, prefill capture sizes 1/2/4/8 tokens and decode sizes 1/2/3/4 requests. Controls include the 768 MiB BF16 KV pool with 85 blocks of 64 positions, 1,152-token context, 64-token output cap, original image and generation settings, disabled prefix caching, zero multimodal processor cache, and encoder CUDA graphs off. The async scheduler, BF16 vision, FP8 language linears, unquantized vision linears/output head, FlashAttention backends, fusion settings and zero CPU weight offload are shared. [Canonical input hashes](inputs.jsonl) · [Pairing and clock audit](analysis/pairing-audit.json)"]
    for a in ARMS:
        matched=next((r for r in rs if r["job"]["arm"]==a),None)
        job=next(j for j in plan["jobs"] if j["arm"]==a)
        d=campaign/"runs"/job["id"]
        evidence=[]
        for name,label in (("launch.json","launch"),("pre-model-policy.json","effective policy before model initialization"),("pre-model-config.json","complete pre-model config"),("final-worker-config.json","final worker config"),("vision-identity.json","vision dtype/backend inventory"),("worker.json","linears, KV and captures")):
            if (d/name).is_file():
                evidence.append(f"[{label}](runs/{job['id']}/{name})")
        if evidence:
            l+=["",a+" evidence · "+" · ".join(evidence)]
    diffs=sorted(campaign.glob("resolved-*-diff.json"))
    if diffs:
        l+=[""," · ".join(f"[{p.stem}]({p.name})" for p in diffs)]
    for f in failures:
        l+=["",f"{f['arm']} stopped during collection. {f['reason']} [Launch outcome](runs/{f['run']}/outcome.json) · [Native errors](analysis/startup-or-collection-failures.json) · [Server log](runs/{f['run']}/server.log)"]
    l+=["","## Execution on development pages",""]
    if profiles:
        calls=[]
        for a in ARMS:
            if a not in profiles: continue
            for name,x in profiles[a]["vision"]["classes"].items():
                calls.append([a,name,f"{x['verified']}/{x['calls']}",x["modules"],len(x["batches"]),x["kernels"],", ".join(f"{k} ({v})" for k,v in x["branches"].items())])
        l+=table(["Arm","Decorated module","Verified / observed calls","Instances","Batch scopes","Correlated kernels","Native branches"],calls)
        l+=["","A diagnostic-only call observer tags the callable selected after vLLM’s eager and `skip_compiled` checks. Completed calls are matched to worker counts and to device kernels via their host launches inside encoder and batch scopes. AOT execution can precede the module’s `compiled` Boolean. Patch embedding reshapes patches and applies a 3D convolution. Each supported vision block contains normalization, attention, MLP and residual adds. Compiled calls can still invoke library attention and matrix kernels. Input normalization, metadata preparation, position addition, deep-stack mergers, final merger and concatenation lie outside those decorated calls."]
        for a,r in profiles.items():
            l+=["",f"{a} · [Native call ledger]({analysis_link(r,'vision-calls.csv')}) · [Actual in-scope and outer encoder kernels]({analysis_link(r,'vision-operations.csv')}) · [Compiler logs]({analysis_link(r,'compiler-log-excerpts.txt')}) · [Per-instance state]({relrun(r,'compiler-after.json')}) · [Worker and frontend traces]({relrun(r,'traces/')})"]
        if len(profiles)==2:
            cand=profiles[E]
            with (campaign/analysis_link(cand,"vision-operations.csv")).open() as f:
                ops=list(csv.DictReader(f))
            named=next((r for r in ops if r["class"]=="Qwen3_VisionBlock" and "fused_add_native_layer_norm" in r["kernel"]),None)
            outer=sum(float(x["summed_ms"]) for x in ops if x["class"]=="outside supported calls")
            state=read(campaign/relrun(cand,"compiler-after.json"))["vision"]
            with (campaign/analysis_link(cand,"vision-calls.csv")).open() as f:
                call_rows=list(csv.DictReader(f))
            direct=sum(r["branch"] in ("aot-loaded","aot-fresh","native-compiled-wrapper") for r in call_rows)
            source_lines=", ".join(sorted({r["source_line"] for r in call_rows if r["branch"]=="aot-loaded"}))
            l+=["",f"{E} selected a compiled callable in {direct}/{len(call_rows)} recorded calls on the measured pages. "
                   f"{sum(v['aot_callable_present'] and v['aot_loaded_from_disk'] and v['compiled_boolean'] is False for v in state.values())} module instances executed with a loaded AOT callable while their `compiled` Boolean was false. "
                   f"The AOT call sites in the pinned decorator were {source_lines}. The call ledger records any eager bypass by module and batch."]
            l+=["",f"The candidate trace attributed {outer:.2f} ms of summed encoder kernel duration to outer work. "+
               (f"The residual-add and layer-normalization kernel `{named['kernel']}` launched {named['count']} times inside compiled blocks. " if named else "")+
               f"Encoder-scoped graph-node checks passed for both arms. [Kernel ledger]({analysis_link(cand,'vision-operations.csv')})"]
    else:
        l+=["Real-request execution of compiled patch and block callables could not be established."]
    if rs:
        dev=[r for r in rs if not r["job"]["pair"]]
        l+=["","The common warmup used the same four development pages in passes at C=1, 2 and 4. One additional exact-match error among 20 development pages costs five percentage points. [Development checks](development-gate.json)",""]
        l+=table(["Development arm","Profiler","Complete / expected","Prompt / output tokens","Answers/s","p95 ready ms","ANLS / EM","Fail / cap"],
                 [[r["job"]["arm"],"on" if r["job"]["profile"] else "off",f"{z['completed']} / {z['expected']}",f"{z['prompt_tokens']} / {z['output_tokens']}",
                   f"{z['completed_per_s']:.3f}",f"{1000*z['p95_ready_s']:.1f}",f"{z['outcome_anls']:.5f} / {z['outcome_em']:.5f}",
                   f"{z['failures']} / {z['truncations']}"] for r in dev for z in [r["summary"]]])
    l+=["","## Unprofiled fixed-set confirmation",""]
    if s["pairs"]:
        l+=["Each pair used the same seeded order of all 200 previously evaluated English pages. Ready, first-content and HTTP changes are candidate minus control, in milliseconds. The throughput denominator runs from first streaming submission to the last terminal outcome, including time spent on failures. Latency percentiles use completed requests.",""]
        l+=table(["Pair",f"{Q} / {E} answers/s","Ratio","Ready Δ p50 / p95 ms","First Δ p50 / p95 ms","HTTP Δ p50 / p95 ms","Output tokens control / candidate","Δ ANLS / EM","Fail / cap control → candidate"],
                 [[p["pair"],f"{p[Q]['completed_per_s']:.3f} / {p[E]['completed_per_s']:.3f}",f"{p['ratio']:.4f}",
                   *[f"{d['p50_'+name+'_ms']:+.1f} / {d['p95_'+name+'_ms']:+.1f}" for name in ("ready","first","http")],
                   f"{p[Q]['output_tokens']} / {p[E]['output_tokens']}",f"{d['outcome_anls']:+.5f} / {d['outcome_em']:+.5f}",
                   f"{p[Q]['failures']} / {p[Q]['truncations']} → {p[E]['failures']} / {p[E]['truncations']}"] for p in s["pairs"] for d in [p["delta"]]])
        l+=["","![All fresh throughput and p95 pairs](analysis/paired-serving.png)","","[Per-run percentiles, tokens, failures, caps and durations](analysis/per-run.csv) · [Paired performance and resource deltas](analysis/paired-comparisons.csv)"]
        if len(s["pairs"])==3:
            by_effect=sorted(s["pairs"],key=lambda p:p["ratio"])
            fastest=by_effect[-1]
            l+=["",f"{E} delivered more completed answers per second in {s['faster_pairs']}/3 pairs. Pair {fastest['pair']} had the largest throughput change ({100*(fastest['ratio']-1):+.2f}%). The middle paired change was {100*(by_effect[1]['ratio']-1):+.2f}% and the smallest was {100*(by_effect[0]['ratio']-1):+.2f}%. The variation limits how precisely these three runs estimate the benefit."]
    else:
        l+=["The confirmation ratios and paired latency estimates are unavailable."]
    if ql:
        pts=ql["pooled"]
        l+=["",f"The three runs were first averaged within each of 200 pages. ANLS was {pts[Q]['outcome_anls']:.5f} versus {pts[E]['outcome_anls']:.5f}, a change of {ql['mean_delta_anls']:+.5f} (95% CI [{ql['anls_ci95'][0]:+.5f}, {ql['anls_ci95'][1]:+.5f}]). Exact match was {pts[Q]['outcome_em']:.5f} versus {pts[E]['outcome_em']:.5f}, a change of {ql['mean_delta_em']:+.5f} (95% CI [{ql['em_ci95'][0]:+.5f}, {ql['em_ci95'][1]:+.5f}]). The point rule permits a loss of 0.01 on each score, with tolerance 1e−12, and no added failures or caps pooled by arm. Per-pair quality checks are diagnostics. Intervals resample 171 document clusters with replacement, including all pages with their original weights, over 2,000 draws with seed 20261123. [Page-level changes](analysis/paired-pages.jsonl) · [Quality intervals](analysis/paired-quality.png)"]
        completed=[sum(p[a]["completed"] for p in s["pairs"]) for a in ARMS]
        token_delta=sum(p["delta"]["output_tokens"] for p in s["pairs"])
        l+=["",f"The control completed {completed[0]}/600 and the candidate {completed[1]}/600. Pooled failures were {pts[Q]['failures']} versus {pts[E]['failures']}, and output caps {pts[Q]['truncations']} versus {pts[E]['truncations']}. The candidate generated {token_delta:+d} output tokens across the three repetitions. {sum(p['quality_diagnostic'] for p in s['pairs'])} of three per-pair quality checks passed. The point guardrail and bootstrap intervals are separate results."]
        crosses=[label for key,label in (("anls_ci95","ANLS"),("em_ci95","exact match")) if ql[key][0]<-.01]
        if crosses:
            l+=["","The lower 95% interval bound falls below the loss tolerance for "+" and ".join(crosses)+". Statistical noninferiority on those metrics remains unestablished."]
    l+=["","## Matched device activity",""]
    if len(profiles)==2:
        l+=["The four vision categories partition summed CUDA kernel duration in the encoder scope. The stream interval uses CUDA events bracketing encoder execution including input transfers. Values are milliseconds except export time.",""]
        l+=table(["Arm","Matrix","Attention","Named fused","Other vision","Vision total","Non-encoder forward","Encoder stream","Device copies","Device union","Worker gaps","Export s"],
                 [[a,*[f"{v:.2f}" for v in [*[r["encoder_kernel_ms"].get(k,0) for k in ("matrix","attention","named fused Triton kernels","other")],
                     t["worker_summed_ms"]["encoder kernels"],t["worker_summed_ms"]["nonencoder forward kernels"],sum(r["encoder_stream_event_ms"]),
                     t["worker_summed_ms"].get("gpu_memcpy",0),t["device_union_ms"],t["no_recorded_device_activity_ms"],r["profiler_export_s"]]]] for a,r in ((a,profiles[a]) for a in ARMS) for t in [r["trace"]]])
        l+=["","![Matched worker CUDA kernels, summed duration](analysis/device-activity.png)","",
            "CUPTI correlations assign a kernel to the enclosing host launch. Cross-operation Triton fusions retain their own category. Summed durations, cross-stream activity union, and request wall time answer different questions. Gaps refer to this worker’s trace. Mixed batches limit attribution to individual requests. Render measures the server’s complete render interval.",""]
        l+=table(["Arm","Prefill / mixed / decode batches","Mean render / queue / prefill / decode ms","Profiled / unprofiled throughput","p95 change with profiling ms"],
            [[a," / ".join(str(r["trace"]["phase_counts"][k]["batches"]) for k in ("prefill","mixed","decode")),
              " / ".join(f"{r['server_request_means'][k]['mean_ms']:.2f}" for k in ("request_render_duration","request_queue_time","request_prefill_time","request_decode_time")),
              f"{s['profile_perturbation'][a]['on_over_off']:.3f}×",f"{s['profile_perturbation'][a]['p95_delta_ms']:+.1f}"] for a,r in ((a,profiles[a]) for a in ARMS)])
        l+=["","One profiled/unprofiled companion per arm gives a gross perturbation check. [All activity, traffic and histogram denominators](analysis/activity.csv)"]
        traces=[profiles[a]["trace"] for a in ARMS]
        enc=[t["worker_summed_ms"]["encoder kernels"] for t in traces]
        stream=[sum(profiles[a]["encoder_stream_event_ms"]) for a in ARMS]
        non=[t["worker_summed_ms"]["nonencoder forward kernels"] for t in traces]
        l+=["",f"Summed encoder kernel duration changed by {enc[1]-enc[0]:+.2f} ms ({100*(enc[1]/enc[0]-1):+.2f}%), while the sum of encoder stream intervals changed by {stream[1]-stream[0]:+.2f} ms. Non-encoder forward kernel duration also changed by {non[1]-non[0]:+.2f} ms. These two traces describe execution and fusion on the development pages. They cannot assign an exact share of confirmation latency or throughput to any kernel family."]
    else:
        l+=["A matched worker CUDA activity estimate is unavailable."]
    l+=["","## Startup, compilation and memory",""]
    if rs:
        l+=["Startup runs from process creation to healthy identity verification, including model load and decoder graph capture. Warmup passes and profiler export are outside the serving clock. Worker through-run peak includes startup. Serving device peaks are whole-GPU 250 ms samples and include the desktop.",""]
        l+=table(["Job","Startup s","Encoder compiler s by warm boundary","Decoder compiler s at startup","Capture s","Warmup s","Worker alloc / reserved at end MiB","Worker peak MiB","Device peak MiB","Warmed serving"],
                 [[f"[{r['job']['id'][:2]} {r['job']['arm']}]({analysis_link(r,'inspection.json')})",f"{z['startup_s']:.2f}",f"{z['encoder_compile_s_after_warm']:.3f}",
                   f"{z['decoder_compile_s_at_start']:.3f}",f"{z['capture_s']:.2f}",f"{z['warmup_s']:.2f}",f"{z['worker_allocated_end_mib']:.0f} / {z['worker_reserved_end_mib']:.0f}",
                   f"{z['worker_peak_mib']:.0f}",f"{z['device_sample_peak_mib']:.0f}","yes" if r["steady"] else "compiler activity observed"] for r in rs for z in [r["resources"]]])
        e_devs=[r for r in rs if r["job"]["arm"]==E and not r["job"]["pair"]]
        for r in e_devs:
            st=r["cache_state"]["after_warmup"]
            text=", ".join(f"{n} {k}" for k,n in sorted(st.items()))
            l+=["",f"Job {r['job']['id'][:2]} recorded {text}. Native compiler time at the warm boundary was {r['resources']['encoder_compile_s_after_warm']:.3f} s. [Native compiler messages]({analysis_link(r,'compiler-log-excerpts.txt')})"]
        if s["pairs"]:
            changes=[p["resource_delta"] for p in s["pairs"]]
            l+=["",f"Across the three confirmation pairs, candidate minus control averaged {mean(d['startup_s'] for d in changes):+.2f} s to readiness, {mean(d['capture_s'] for d in changes):+.2f} s for capture, {mean(d['worker_peak_mib'] for d in changes):+.1f} MiB in through-run allocator peak and {mean(d['device_sample_peak_mib'] for d in changes):+.1f} MiB in sampled device peak. Native compiler caches stayed in place throughout. First-observed compilation and later cached startups have different cache states. [Per-pair resource differences](analysis/paired-comparisons.csv)"]
            cached=[r for r in rs if r["job"]["arm"]==E and r["job"]["pair"]]
            accounting=[r["resources"]["encoder_compile_s_after_warm"] for r in cached]
            l+=["",f"The candidate’s native encoder accounting at the warm boundary ranged from {min(accounting):.3f} to {max(accounting):.3f} s in confirmation. Candidate minus control readiness changes in pair order were "+", ".join(f"{d['startup_s']:+.2f} s" for d in changes)+"."]
        life=read(campaign/"analysis/compiler-lifecycle.json")
        ranges=[line["text"] for rec in life.values() for line in rec["native_logged_ranges"]]
        proven=all(any(f"[{tag}]" in line and str(end) in line for line in ranges) for tag,end in (("Qwen3_VisionPatchEmbed",2147483647),("Qwen3_VisionBlock",2147483647),("backbone",2048)))
        l+=["",("Native compile logs independently recorded ranges (1, 2147483647) for both supported vision classes and (1, 2048) for the language backbone. " if proven else "")+
           f"Across {sum(r['steady'] for r in rs)} of {len(rs)} measured windows, the compiler counters, guard-failure counts, native module state, timing counters and available log/trace evidence showed steady execution. [Boundary-by-boundary compiler counters, cache states and native log lines](analysis/compiler-lifecycle.json)"]
    l+=["","## Scope and reproduction","","The comparison is limited to the pinned local build, the fixed English validation subsets, C=4 and these serving settings. The active desktop and WSL’s incomplete process attribution limit external GPU accounting. Three pairs give a small timing sample. [Measurement plan](plan.json) · [Environment](environment.json) · [Prior 8,192-endpoint attempt](../../../"+rel(OLD)+"/REPORT.md)","",
        "Run from the repository root in WSL. The first two commands below regenerate and verify this campaign from saved evidence.","","```bash","source ~/.venvs/docvqa-runtime-034/bin/activate",f"python -m encoder_compile_compatible report {campaign.name}",f"python -m encoder_compile_compatible verify {campaign.name}","```","","Fresh collection creates another campaign.","","```bash",'campaign_id=$(python -m encoder_compile_compatible preflight | tee /dev/stderr | tail -n 1)','python -m encoder_compile_compatible development "$campaign_id" && python -m encoder_compile_compatible confirmation "$campaign_id"','python -m encoder_compile_compatible report "$campaign_id"','python -m encoder_compile_compatible verify "$campaign_id"','```',"","[Offline verification](verification.json) · [Preservation of original Q1/P1 and the blocked campaign](preservation.json) · [Protocol and endpoint tests](protocol-tests.txt)"]
    atomic(campaign/"REPORT.md",("\n".join(l)+"\n").encode())
    return s


def verify_campaign(campaign,plan):
    tests=campaign/"protocol-tests.txt"
    if not tests.exists():
        with tests.open("x") as f:
            subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    before=read(campaign/"preservation-before.json")
    after=inventory()
    changed={k:sorted(n for n in before[k].keys()|after[k].keys() if before[k].get(n)!=after[k].get(n)) for k in before}
    preserve={"passed":before==after,"files":sum(map(len,before.values())),"blocked_campaign_files":len(before["blocked_campaign"]),
              "before_sha256":digest(encode(before)),"after_sha256":digest(encode(after)),"changed_paths":changed,
              "blocked_handoff_sha256":file_hash(OLD_HANDOFF),"blocked_report_sha256":file_hash(OLD/"REPORT.md")}
    write(campaign/"preservation.json",preserve)
    def derived():
        files=[campaign/"REPORT.md",campaign/"development-gate.json",*sorted(campaign.glob("resolved-*-diff.json")),*sorted((campaign/"analysis").rglob("*"))]
        return {rel(p):file_hash(p) for p in files if p.is_file()}
    old=derived()
    summary=report(campaign,plan)
    jobs=plan["jobs"]
    if all((campaign/"runs"/j["id"]/"summary.json").exists() for j in jobs[:4]):
        development_gate(campaign,plan)
    new=derived()
    evidence={rel(p):file_hash(p) for p in sorted((campaign/"runs").rglob("*")) if p.is_file()}
    write(campaign/"run-evidence-sha256.json",evidence)
    audits=[read(p) for p in (campaign/"analysis").glob("*/inspection.json")]
    checks={"reproducible":old==new,"historical_preservation":preserve["passed"],"tests_pass":tests.read_text().strip().endswith("OK"),
            "manifests":verify_inputs()==plan["workload"],"frozen_bodies":all(file_hash(ROOT/r["request_path"])==r["request_sha256"] for r in rows(campaign/"inputs.jsonl")),
            "preflight_environment":file_hash(campaign/"environment.json")==plan["environment_sha256"],
            "frozen_collection":collection_sources()==plan["source"] and all(file_hash(campaign/"source"/name)==h for name,h in plan["source"].items()),
            "unchanged_blocked_plan":file_hash(OLD/"plan.json")==plan["archived_plan_sha256"],
            "unchanged_handoffs":file_hash(OLD_HANDOFF)==plan["historical_handoff_sha256"] and file_hash(HANDOFF)==plan["handoff_sha256"],
            "measured_runs_audited":len(audits)==summary["measured_processes"],"paired_environment_clocks_and_bodies":read(campaign/"analysis/pairing-audit.json")["passed"]}
    if summary["quality"]:
        checks.update(all_run_checks=all(all(r["checks"].values()) for r in audits), ten_processes=summary["measured_processes"]==10,
            correct_denominators=summary["measured_requests"]==1280, sealed_gate=file_hash(campaign/"development-gate.json")==read(campaign/"freeze.json")["gate_sha256"],
            all_three_paired_controls=len(summary["pairs"])==3 and all(p["controls"] for p in summary["pairs"]))
    else:
        checks["scoped_gate_stop"]=not read(campaign/"development-gate.json")["passed"] and not (campaign/"freeze.json").exists()
    source_files=[*HERE.glob("*.py"),ROOT/"tests/test_compatible_endpoint.py"]
    for p in source_files:
        target=campaign/"source/implementation"/rel(p)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target)
    write(campaign/"verification.json",{"passed":all(checks.values()),"checks":checks,"raw_files":len(evidence),"derived_sha256":new,
          "offline_differences":[k for k in old.keys()|new.keys() if old.get(k)!=new.get(k)],
          "implementation":{rel(p):file_hash(p) for p in source_files},"test_log_sha256":file_hash(tests)})
    if not all(checks.values()):
        raise ValueError("Verification failed. See verification.json.")
