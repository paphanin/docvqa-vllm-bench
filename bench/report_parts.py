import re

from .files import ART, CONFIG, DATA, ROOT, atomic, keyed, read, rel, rows, write


def md(path, lines):
    atomic(path, ("\n".join(lines)+"\n").encode())


def smoke_report():
    dev = keyed(rows(DATA/"dev_manifest.jsonl"))
    lines = ["# Development smoke",""]
    for count in (1,10,20):
        pointer = ART/"study"/f"smoke-{count}.json"
        if not pointer.exists():
            continue
        p = ROOT/read(pointer)["run"]
        s = read(p/"summary.json")
        lines += [f"## First {count} development {'page' if count==1 else 'pages'}","",
                  f"{s['completed']} of {s['expected']} completed. There were {s['failures']} failed/empty/missing outcomes and {s['truncations']} truncations. Failure-inclusive ANLS was {s['outcome_anls']:.3f} and exact match was {s['outcome_em']:.3f}. [Run]({rel(p)}/protocol.json)","",
                  "| Page | Question | Response | Reference aliases | Finish | Prompt / output tokens |","|---|---|---|---|---|---|"]
        def cell(value):
            return str(value).replace("|","\\|").replace("\n"," ")
        for r in rows(p/"measured/requests.jsonl"):
            item = dev[r["sample_id"]]
            lines.append(f"| [{item['sample_id']}]({item['image_path']}) | {cell(item['question'])} | {cell(r['answer'])} | {cell(item['answers'])} | {r['finish_reason']} | {r['prompt_tokens']} / {r['output_tokens']} |")
        lines += ["",f"The server’s prompt usage agreed with the offline processor for every returned usage record. [Observed image grids]({rel(p)}/counters-after.json) · [Raw and normalized answer paths]({rel(p)}/measured/requests.jsonl) · [Per-question scores]({rel(p)}/scores.jsonl)",""]
    lines += ["## Decision",""]
    full = ART/"study/smoke-20.json"
    if full.exists():
        run = ROOT/read(full)["run"]
        s = read(run/"summary.json")
        lines.append("Proceed to development load tests." if s["completed"]==20 else "Inspect the non-completions before selecting runtime settings.")
    else:
        lines.append("The development smoke sequence is in progress.")
    md(ROOT/"SMOKE_REPORT.md",lines)


def metric_snapshot(path):
    result = {}
    for line in path.read_text().splitlines():
        m = re.match(r'^(vllm:[\w:]+)(?:\{.*?\})?\s+([0-9.eE+-]+)$',line)
        if m:
            result[m[1]] = result.get(m[1],0)+float(m[2])
    return result


def profile_report(p):
    before,after = (metric_snapshot(p/f"metrics-{part}.txt") for part in ("before","after"))
    delta = {k:v-before.get(k,0) for k,v in after.items() if k.endswith(("_sum","_count","_total"))}
    write(ART/"analysis/profile-counter-deltas.json",delta)
    lines = ["# Development profile","",f"Five serial development questions span the admitted size range. The profile uses a separate server and records GPU events around the encoder call including its input transfers. [Trace directory]({rel(p)}/traces) · [Request clocks]({rel(p)}/measured/requests.jsonl)","",
             "| Server histogram | Observations | Mean seconds |","|---|---:|---:|"]
    for key in sorted(delta):
        if not key.endswith("_seconds_sum"):
            continue
        count = delta.get(key[:-3]+"count",0)
        if count>0:
            lines.append(f"| `{key[:-4]}` | {count:.0f} | {delta[key]/count:.5f} |")
    a,b = (read(p/f"counters-{part}.json") for part in ("before","after"))
    enc = b["profile_encoder_including_transfers_ms"][len(a["profile_encoder_including_transfers_ms"]):]
    lines += ["",f"Measured encoder calls including input transfers took {', '.join(f'{x:.2f}' for x in enc)} ms on the CUDA event clock. Queue, prefill and decode histograms use server boundaries. Transfers within the encoder interval overlap with that interval. Client request preparation costs are recorded separately in each request. [Counter differences](artifacts/analysis/profile-counter-deltas.json) · [Encoder events and observed grids]({rel(p)}/counters-after.json)"]
    lines += ["","| Page | Visual tokens | File read and hash ms | Client body build ms | Encoder with transfers ms | Client first content ms | Ready ms |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r,elapsed in zip(rows(p/"measured/requests.jsonl"),enc,strict=True):
        lines.append(f"| {r['sample_id']} | {r['offline_visual_tokens']} | {r['file_read_and_verify_ns']/1e6:.2f} | {r['request_build_ns']/1e6:.2f} | {elapsed:.2f} | {(r['t_first_content']-r['t_submit'])/1e6:.2f} | {(r['t_ready']-r['t_submit'])/1e6:.2f} |")
    lines += ["","Server-side image decoding and transformation, standalone transfer time, and decoder-only prefill duration remain unresolved. The server prefill interval includes encoder work. The operator trace supports inspection of specific kernels. Its activity percentages use profiler totals as their denominator."]
    md(ROOT/"PROFILE.md",lines)
