"""Render the bounded comparison from saved inspections and gate decisions."""
import csv
import sys
from pathlib import Path

from bench.files import read
from .plan import checked


def render(c):
    plan=checked(c)
    out=c/"analysis"
    out.mkdir(exist_ok=True)
    stats=[read(p) for p in sorted(out.glob("*/inspection.json"))]
    comparison=read(out/"comparison.json") if (out/"comparison.json").exists() else None
    gate=read(c/"development-gate.json") if (c/"development-gate.json").exists() else None
    stop=read(c/"blocker.json") if (c/"blocker.json").exists() else None
    summary=read(c/"provenance/weight-check.json")
    lines=["# Native NVFP4 versus historical Q1",""]
    if comparison:
        pairs=comparison["pairs"]
        quality=comparison["quality"]
        benefit=all(p["ratio"]>1 for p in pairs)
        lines += [f"Three fresh, unprofiled pairs served five consecutive passes per process. N1/Q1 throughput ratios were {', '.join(format(p['ratio'],'.4f') for p in pairs)}, with geometric mean **{comparison['geometric_mean']:.4f}**. The pooled point quality guardrail **{'passed' if quality['passed'] else 'failed'}**. [Paired comparisons](analysis/paired-comparisons.csv) · [Page-level quality](analysis/quality.json)",""]
        if not quality["passed"]:
            lines+=["**Keep Q1.** The native FP4 deployment exceeded the frozen quality or failure limits.",""]
        elif benefit:
            lines+=["N1 completed more answers per second in all three pairs. Its deployment tradeoff is specific to the measured fixed capacity and shared desktop.",""]
        else:
            lines+=["**Keep Q1 as the serving incumbent.** The three pairs do not show a consistent throughput gain. Resident model memory is a separate deployment consideration.",""]
    elif stop:
        lines += [f"**Keep Q1.** {stop['conclusion']} [Retained blocker evidence](blocker.json)",""]
        q,n=(j["id"] for j in plan["jobs"][:2])
        free=int(stop["last_single_job_observation"]["available_KiB"])/2**20
        objs=len(stop["local_artifacts"]["compiled_objects"])
        lines += ["## Where N1 stopped","",
                  f"The worker selected FlashInferCutlassNvFp4LinearKernel. FlashInfer began building its SM120 extension at 14:42:16 Bangkok time. The engine logged SIGTERM at 14:52:34. The native build did not produce a loadable shared object. The build was also interrupted with two Ninja jobs and with one. The serial attempt’s last sample recorded {free:.1f} GiB of available guest memory. There were {objs} compiled object files at closeout. The sender of SIGTERM and the cause of the later WSL stops remain unknown. [N1 startup log](runs/{n}/server.log) · [Serial-build samples](startup-recovery/compiler-resumed-j1.csv) · [Final local inventory](startup-recovery/final-local-artifacts.json)","",
                  f"The model loader logged **7.2 GiB** for N1 and **10.07 GiB** for Q1. N1 never reached readiness, so sustained serving memory, final KV layout, measured latency, quality and throughput remain unknown for N1. There were zero N1 requests, zero matched profiles and zero confirmation pairs. The frozen compatibility rule requires an observed fallback to try a different backend. The log shows native selection followed by an interrupted build. [Q1 load log](runs/{q}/server.log) · [N1 load log](runs/{n}/server.log) · [Effective pre-model config diff](resolved-development-startup-diff.json)","",
                  "All 144 input/weight global-scale comparisons across the checkpoint’s fused Q/K/V and gate/up groups agreed. The retained startup logged no differing-global-scale warning. The Apache-2.0 model card reports 512 UltraChat calibration sequences of up to 2048 tokens. Its H100 evaluation used Marlin W4A16. Real-request SM120 W4A4 accuracy remains unknown. [Model card](provenance/README.md) · [Fused scale values](provenance/fused-scales.json) · [Startup warning inventory](blocker.json)",""]
    elif gate and not gate["passed"]:
        failed=", ".join(k for k,v in gate["checks"].items() if not v)
        lines += [f"**Keep Q1.** Development stopped at {failed}. The confirmation sequence remained sealed and unmeasured. [Development gate](development-gate.json)",""]
    lines+=["## Deployment and inputs","",
            f"The pinned community checkpoint reproduced the official FP8 tokenizer, rendered input IDs, processed pixels and image grids for all 220 pages. All {summary['equal']} of {summary['compared_unquantized']} checked vision, merger, embedding and output-head tensors were byte-identical. The publisher did not identify its original BF16 weight revision. The comparison therefore applies to the two published deployments. [Immutable snapshot and hashes](provenance/snapshot.json) · [Publisher card](provenance/README.md) · [Recipe](provenance/recipe.yaml) · [Input check](input-check.json) · [Tensor comparison](provenance/weight-check.json)","",
            "Both launches requested historical Q1’s 8192 compile endpoint, 2048-token scheduler budget, 768 MiB BF16 KV allocation, 64-position blocks and C=4. The pre-model snapshots show encoder compilation and encoder graphs off in both. The ready Q1 worker verified 85 blocks. Canonical bodies carry the same served alias, image bytes and output settings. The original four warmup pages are disjoint from confirmation and recur in the historical development sequence. The shared desktop and operating-system file cache can influence timing. [Frozen plan](plan.json) · [Requested configuration differences](requested-diff.json)","",
            "The WSL sampler targeted 250 ms, retained the driver’s raw wall timestamp and bracketed each GPU query with the same monotonic clock domain as the streaming client. Sequence numbers and driver support masks distinguish missing readings from inactivity. [Sampler check](telemetry-check.json) · [Field schema](telemetry-verified/telemetry-schema.json)",""]
    lines+=["The handoff describes the pages as PNGs. All 220 frozen files have JPEG signatures and use the image/jpeg MIME type in the canonical requests. The campaign preserved the archived bytes in the inputs prepared for both arms. [Encoding audit](image-encoding.json)","",
            "The launch requested the same language compilation and fusion policy. In the pinned dispatcher, the FP8 custom operator enables the dedicated normalization/quantization pass for Q1. N1 resolved that pass off and retained activation/quantization fusion. Its actual activation kernels are a property of this deployment. [Pinned native fusion rules](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py#L176-L194)",""]
    if (c/"startup-recovery/result.json").exists():
        build=read(c/"startup-recovery/result.json")
        lines += [f"The first N1 startup received SIGTERM while compiling the native SM120 kernel. Readiness, warmup and serving had not begun. Guest logs include a CUDA compiler out-of-memory kill. Its relationship to the later SIGTERM is unresolved. A build of the same installed kernel with {build['max_jobs']} Ninja job(s) {'completed' if build['passed'] else 'stopped'} after {build['seconds']:.2f} s in its final invocation. Earlier partial build work and interruptions are additional costs. Subsequent N1 readiness times use the resulting local build cache. [Original startup log](runs/{plan['jobs'][1]['id']}/server.log) · [Guest memory events](startup-recovery/kernel-events.txt) · [Build evidence](startup-recovery/result.json)",""]
    if stats:
        lines+=["## Measured runs","","Latencies are for completed answers. The rate includes the entire first-submit to last-terminal interval. Memory columns give model-load allocation and sampled whole-device serving peak, respectively. Each row links to its request, scoring, memory, graph, timing and pause evidence.","",
                "| Run | Answers / attempts | Answers/s | Ready p50 / p95 (ms) | First p50 / p95 (ms) | HTTP p50 / p95 (ms) | Fail / cap | ANLS / EM | Output tokens | Memory (MiB) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in stats:
            s,z=r["summary"],r["resources"]
            def times(k):
                return " / ".join(f"{1000*s[f'p{p}_{k}_s']:.1f}" for p in (50,95))
            lines.append(f"| [{r['directory'][:9]}](analysis/{r['directory']}/inspection.json) | {s['completed']} / {s['attempted']} | {s['completed_per_s']:.3f} | {times('ready')} | {times('first')} | {times('http')} | {s['failures']} / {s['truncations']} | {s['outcome_anls']:.4f} / {s['outcome_em']:.4f} | {s['output_tokens']} | {z['model_load_MiB']:.0f} / {z['peak_device_serving_MiB']:.0f} |")
        lines+=["","| Run | Startup / compile by end of warmup / capture / warmup (s) | Resident model storage (MiB) | Worker end allocated / reserved / peak (MiB) | Replayed / steps | Padding tokens | Images executed | Warmed serving |",
                "|---|---:|---:|---:|---:|---:|---:|---|"]
        per=[]
        for r in stats:
            z=r["resources"]
            g=r["graph"]["all"]
            lines.append(f"| {r['directory'][:9]} | "+" / ".join(f"{z[k]:.2f}" for k in ("startup_s","compile_after_warm_s","capture_s","warmup_s"))+
                         f" | {z['unique_storage_MiB']:.0f} | "+" / ".join(f"{z[k]:.0f}" for k in ("allocated_end_MiB","reserved_end_MiB","peak_worker_MiB"))+
                         f" | {g['replayed_steps']} / {g['steps']} | {g['padding_tokens']} | {r['images']['executed_image_items']} | {'yes' if r['steady'] else 'no'} |")
            per.append({"run":r["directory"],**{k:v for k,v in r["summary"].items() if not isinstance(v,list)},**z,
                        "scheduled_prefill_tokens":g["prefill_tokens"],"scheduled_decode_tokens":g["decode_tokens"],
                        "steps":g["steps"],"replayed_steps":g["replayed_steps"],"fallback_steps":g["fallback_steps"],
                        "padding_tokens":g["padding_tokens"],"paused_intervals":r["pause_count"],"warmed":r["steady"]})
        with (out/"per-run.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=per[0])
            writer.writeheader()
            writer.writerows(per)
        lines+=["","Startup includes capture and any startup JIT. Warmup is separate. Compiler bookkeeping measures a subset of startup work. The per-run CSV separates parameter bytes, model-load allocation, worker peaks and device peak. [Per-run measurements](analysis/per-run.csv)",""]
    profiles=[r for r in stats if r["job"]["profile"]]
    if profiles:
        lines+=["## Matched development profiles","","| Arm | Correlated language execution | Vision matrix / attention / named fused / other (ms) | Device union (ms) |",
                "|---|---|---:|---:|"]
        for r in profiles:
            t=read(out/r["directory"]/"trace-evidence.json")
            enc=t["encoder_summed_ms"]
            counts=", ".join(f"{n:,} {k}" for k,n in t["language_device_counts"].items())
            lines.append(f"| [{r['job']['arm']}](analysis/{r['directory']}/trace-evidence.json) | {counts} | "+
                         " / ".join(f"{enc.get(k,0):.1f}" for k in ("matrix","attention","named fused Triton kernels","other"))+
                         f" | {t['trace']['device_union_ms']:.1f} |")
        lines+=["","The trace evidence contains host-launch/device correlations by real batch, separate sums for language work, copies and unidentified kernels, and union time across GPU streams. Realized batches and profiler overhead limit end-to-end attribution. [Development checks](development-gate.json)",""]
    if gate and gate.get("profile_companion_throughput_ratio"):
        lines+=["The profiled-to-unprofiled development throughput ratios were "+
                ", ".join(f"{k} {v:.3f}" for k,v in gate["profile_companion_throughput_ratio"].items())+
                ". [Gate and perturbation](development-gate.json)",""]
    if comparison:
        q=comparison["quality"]
        lines+=["## Fixed-set confirmation","","| Pair | N1/Q1 rate | N1 minus Q1 ready p95 (ms) | Model-load difference (MiB) |",
                "|---:|---:|---:|---:|"]
        for p in comparison["pairs"]:
            lines.append(f"| {p['pair']} | {p['ratio']:.4f} | {p['p95_ready_delta_ms']:+.1f} | {p['model_load_delta_MiB']:+.0f} |")
        lines+=["",f"ANLS changed by {q['mean_delta_anls']:+.5f} (95% document-cluster interval {q['anls_ci95']}); exact match changed by {100*q['mean_delta_em']:+.2f} percentage points (fraction-scale interval {q['em_ci95']}). Each page contributed 15 repeated observations per arm. There are 200 unique pages in 171 documents. The point rule and statistical intervals answer different questions. Pass rates use each pass’s first submit through its last terminal and overlap across pass boundaries. Capacity above C=4 was unmeasured. [Cluster bootstrap](analysis/quality.json) · [All paired page changes](analysis/paired-pages.jsonl)",""]
    lines+=["## Evidence and reproduction","","The completed encoder-compilation audit retains all three original confirmation pairs and their full makespans. Compiled vision execution was verified. A consistent serving benefit was not established. [Archived audit](../../reviews/20261125T061619Z-b2d6d124eb-first-confirmation/REPORT.md)","",
            "Use the pinned WSL interpreter from the repository root. The offline commands read the retained requests, worker records and configuration. [Reproduction commands](REPRODUCE.md) · [Historical archive verification](preservation.json)",""]
    (c/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    render(Path(sys.argv[1]).resolve())
