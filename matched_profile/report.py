"""Render the diagnostic report and its one grouped activity figure from saved runs."""
from bench.files import atomic


def kernel_groups(trace):
    sums = trace["worker_summed_ms"]
    prefix = "nonencoder forward / "
    matrices = sum(sums.get(prefix + family, 0) for family in (
        "BF16 GEMM/GEMV", "DeepGEMM FP8 GEMM", "DeepGEMM split-K reduction"))
    values = [sums.get("encoder kernels", 0), matrices, sums.get(prefix+"FP8 quantization/fusions", 0),
              sums.get(prefix+"FlashAttention", 0)]
    return [*values, max(0., sums["kernel"] - sum(values))]


def figure(path, profiled):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import numpy as np

    labels = ["Vision encoder", "GEMM / GEMV¹", "FP8 quantization / fusions¹",
              "FlashAttention¹", "Other / unattributed"]
    fig, ax = plt.subplots(figsize=(9.0, 4.7), layout="constrained")
    y = np.arange(len(labels))
    peak = 1
    for offset, color, r in zip((-.18, .18), ("#295973", "#aa552e"), profiled):
        values = kernel_groups(r["trace"])
        legend = "B0 · BF16" if r["condition"] == "B0" else "Q1 · official FP8"
        bars = ax.barh(y + offset, values, height=.31, color=color, label=legend)
        ax.bar_label(bars, labels=[f"{v:,.0f}" for v in values], padding=4, fontsize=9)
        peak = max(peak, *values)
    ax.set_xlim(0, peak * 1.16)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Summed CUDA kernel activity over 20 pages (ms)")
    ax.set_title("Matched development profiles at four clients", loc="left", weight="bold")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower right")
    fig.supxlabel("¹ Outside the encoder in a correlated forward batch. Kernel durations can overlap.", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def render(campaign, results, audit):
    out = campaign / "analysis"
    profiled = [r for r in results if r["profile"]]
    figure(out / "matched-activity.png", profiled)
    lines = ["# Matched B0/Q1 development diagnostic", "",
             f"Campaign `{campaign.name}` used four fresh processes. The pairing audit passed {sum(audit['checks'].values())} of {len(audit['checks'])} checks. [Audit](pairing-audit.json) · [Frozen plan](../plan.json) · [Archive preservation](../preservation.json)", "",
             "| Run | Profiler | Complete | First content p50 / p95, ms | HTTP end p50 / p95, ms | Ready p50 / p95, ms | Makespan, s | Completed/s | Prompt / output tokens | ANLS / EM |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        s = r["summary"]
        def pct(k):
            return f"{s['p50_'+k+'_s']*1000:.1f} / {s['p95_'+k+'_s']*1000:.1f}"
        lines.append(f"| [{r['run']}](../runs/{r['run']}/protocol.json) | {'On' if r['profile'] else 'Off'} | {s['completed']}/{s['expected']} | {pct('first')} | {pct('http')} | {pct('ready')} | {s['makespan_s']:.4f} | {s['completed_per_s']:.3f} | {s['prompt_tokens']} / {s['output_tokens']} | {s['outcome_anls']:.4f} / {s['outcome_em']:.3f} |")
    lines += ["", "The four runs share the 20 request bodies, initial client concurrency, warm-up and decoder controls. The paired-request file contains actual terminal outcomes, answer paths, token counts and monotonic clocks. Each companion is one unprofiled sample. [Paired requests](paired-requests.jsonl)", "",
              "## Worker observations", "", "![Grouped worker kernel activity](matched-activity.png)", "",
              "| Worker measure | B0 | Q1 | Unit and scope |", "|---|---:|---:|---|"]
    t, u = (r["trace"] for r in profiled)
    for name, b, q in zip(("Encoder kernels","Forward GEMM/GEMV outside encoder, including DeepGEMM reductions",
                           "Forward FP8 quantization and fusions outside encoder","Forward FlashAttention outside encoder",
                           "Other and unattributed kernels"), kernel_groups(t), kernel_groups(u)):
        lines.append(f"| {name} | {b:.2f} | {q:.2f} | ms, sum of device activities |")
    for k, label in (("gpu_memcpy", "CUDA copies"), ("gpu_memset", "CUDA memory sets"), ("all device activities", "All recorded kernels, copies and memory sets")):
        lines.append(f"| {label} | {t['worker_summed_ms'].get(k,0):.2f} | {u['worker_summed_ms'].get(k,0):.2f} | ms, sum of device activities |")
    for k, label in (("first_to_last_device_ms","First to last worker device activity"),("device_union_ms","Union across worker CUDA streams"),
                    ("no_recorded_device_activity_ms","No recorded worker activity inside that span"),("largest_observed_gap_ms","Largest uncovered interval")):
        lines.append(f"| {label} | {t[k]:.2f} | {u[k]:.2f} | ms, worker timeline |")
    lines += ["", "The encoder column uses device activities whose CPU launch occurs in the archived encoder annotation. Other forward work uses the worker’s native execution annotation. CUPTI correlation IDs tie ordinary launches and graph replays to their host thread. The remaining category retains sampling, unnamed kernels and device work without a unique launch scope. Copies and memory sets have separate rows. Host annotation durations are recorded separately. [Activity table with scopes, counts and units](activity.csv)", "",
              "## Realized batches and coverage", "", "| Job | Prefill batches | Mixed batches | Decode batches | Empty steps | Scheduled context / decode tokens | CUDA activities with unique launch / total |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in profiled:
        z = r["trace"]
        phase = z["phase_counts"]
        b = [str(phase[k]["batches"]) for k in ("prefill","mixed","decode","empty")]
        lines.append(f"| [{r['condition']}]({r['run']}/batches.csv) | {' | '.join(b)} | {sum(v['context_tokens'] for v in phase.values())} / {sum(v['decode_tokens'] for v in phase.values())} | {z['device_events_with_unambiguous_launch']} / {z['activity_counts']['all device activities']} |")
    lines += ["", "Batch rows record actual request and token counts. Mixed batches retain their own attribution. The GPU union merges activity intervals across streams on device zero. Uncovered intervals describe gaps in this worker trace. Other processes and CPU causes of those gaps remain unobserved.", "",
              "## Counter and clock boundaries", "", "| Profile | Mean render / queue / prefill / decode, ms per request | Encoder CUDA-event sum, ms (calls) | Worker trace lead / tail margin, ms | Stop-and-flush, s |", "|---|---:|---:|---:|---:|"]
    for r in profiled:
        z, s = r["trace"], r["server_request_means"]
        means = " / ".join(f"{s[k]['mean_ms']:.3f}" if k in s else "unobserved" for k in ("request_render_duration","request_queue_time","request_prefill_time","request_decode_time"))
        clock = z["clocks"]["worker"]
        lines.append(f"| {r['condition']} | {means} | {sum(r['encoder_stream_event_ms']):.2f} ({len(r['encoder_stream_event_ms'])}) | {clock['start_margin_ms']:.2f} / {clock['end_margin_ms']:.2f} | {r['profiler_flush_s']:.3f} |")
    lines += ["", "Server histograms measure overlapping request intervals at C=4. The encoder CUDA-event interval includes input transfers and any gaps on its stream. Raw CUDA kernels, memcpy and memset use Chrome trace microseconds. To check capture boundaries, the exporter’s base epoch is added to those timestamps and compared with bracketed client realtime/monotonic clock samples. No frontend duration is subtracted from a worker duration. Server render time includes broader request preparation. Image decoding, resizing and transfer-only CPU cost remain unresolved.", "",
              "The repeatable performance comparison remains the original 200-page unprofiled confirmation. [Benchmark report](../../../../BENCHMARK_REPORT.md)"]
    atomic(out / "REPORT.md", ("\n".join(lines)+"\n").encode())
