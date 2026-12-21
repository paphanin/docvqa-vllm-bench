"""Publish the completed offline audit with the handoff's full six-run timeline export."""
import csv
import sys
from pathlib import Path

from bench.files import ART, file_hash, read, rel, rows
from .plan import OLD


def publish(c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest=c/"analysis/previous-encoder"
    dest.mkdir(parents=True,exist_ok=True)
    source=ART/"reviews/20261125T061619Z-b2d6d124eb-first-confirmation"
    manifest=read(OLD/"run-evidence-sha256.json")
    raw=[]
    fig,axes=plt.subplots(2,1,figsize=(8,5),height_ratios=(2,1),sharex=True,layout="constrained")
    for path in sorted((OLD/"runs").glob("*"))[4:]:
        request_file=path/"measured/requests.jsonl"
        assert file_hash(request_file)==manifest[rel(request_file)]
        requests=sorted(rows(request_file),key=lambda r:r["t_submit"])
        start=requests[0]["t_submit"]
        events=[]
        for i,r in enumerate(requests,1):
            end=r["t_ready"] or r["t_failure"]
            raw.append({"run":path.name,"submit_rank":i,"page":r["sample_id"],"t_submit_ns":r["t_submit"],
                        "t_first_content_ns":r["t_first_content"],"t_terminal_ns":end,
                        "submit_s":(r["t_submit"]-start)/1e9,"terminal_s":(end-start)/1e9,"status":r["status"],
                        "finish_reason":r["finish_reason"],"prompt_tokens":r["prompt_tokens"],"output_tokens":r["output_tokens"]})
            events.extend([((r["t_submit"]-start)/1e9,1),((end-start)/1e9,-1)])
        if path.name[:2] in ("05","06"):
            label=path.name[3:11]
            color="#1d5980" if label.startswith("Q1") else "#a34d1b"
            submits=[(r["t_submit"]-start)/1e9 for r in requests]
            ready=sorted((r["t_ready"]-start)/1e9 for r in requests)
            for v,style,detail in ((submits,"--","submitted"),(ready,"-","ready")):
                axes[0].step([0]+v,range(201),where="post",color=color,ls=style,lw=1.5,label=f"{label} {detail}")
            t,active=[0],[0]
            for stamp,change in sorted(events):
                t.append(stamp)
                active.append(active[-1]+change)
            axes[1].step(t,active,where="post",color=color,lw=1,label=label)
    with (dest/"request-timeline.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=raw[0])
        w.writeheader()
        w.writerows(raw)
    axes[0].set(ylabel="Cumulative requests",ylim=(0,100),title="First encoder confirmation pair, from first submission")
    axes[1].set(xlabel="Client monotonic time (s)",ylabel="Requests in flight",ylim=(-.1,4.3),xlim=(0,9))
    for ax in axes:
        ax.axvspan(3.2193,6.3814,color="#e2e9ef",zorder=0)
        ax.legend(ncol=2,fontsize=8,loc="upper left" if ax is axes[0] else "lower right")
    fig.savefig(dest/"completion.png",dpi=150)
    plt.close(fig)
    import os
    link=os.path.relpath(source/"REPORT.md",dest).replace(os.sep,"/")
    (dest/"AUDIT.md").write_text(f"""# Archived encoder-compilation outcome

Real requests executed compiled vision code. A consistent serving benefit was not established. The three original ratios, including the full first control interval, are 1.1897, 1.0076 and 0.9975. Historical Q1 remains the incumbent. [Completed offline audit]({link})

Four occupied slots and a coincident dip in sampled GPU activity explain where most of the first pair’s elapsed-time difference occurred. The underlying cause is unresolved from retained evidence. The complete request clocks and counts below supplement the existing audit. [Six-run timeline](request-timeline.csv) · [Submissions, completions and in-flight counts](completion.png)
""",encoding="utf-8")


if __name__=="__main__":
    publish(Path(sys.argv[1]).resolve())
