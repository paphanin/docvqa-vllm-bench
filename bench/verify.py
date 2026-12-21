"""Check archived HTTP inputs, raw SSE, clocks and pairings without inference."""
import base64
import json
from collections import Counter

from .data import verify
from .files import ART, CONFIG, DATA, ROOT, digest, file_hash, keyed, read, rows, write
from .inputs import message


def main():
    inputs=verify()
    records=keyed(rows(DATA/"dev_manifest.jsonl")+rows(DATA/"eval_manifest.jsonl"))
    contract=read(CONFIG/"request.json")
    bodies=set()
    totals=Counter()
    grids=0
    for p in sorted((ART/"runs").iterdir()):
        outcome=p/"outcome.json"
        if not outcome.exists() or read(outcome)["state"]!="measured":
            continue
        proto=read(p/"protocol.json")
        if not (p/"cleanup.json").exists() or read(p/"startup.json")["process_group"]!=read(p/"cleanup.json")["owned_process_group"]:
            raise ValueError(f"missing owned-process cleanup in {p}")
        req=rows(p/"measured/requests.jsonl")
        lookup=keyed(req)
        if list(lookup)!=proto["sample_order"]:
            raise ValueError(f"unexpected submission order in {p}")
        if proto["stage"] in ("smoke","profile"):
            before=read(p/"counters-before.json")["observed_grids"]
            actual=read(p/"counters-after.json")["observed_grids"][len(before):]
            if [r["grid_thw"] for r in actual]!=[r["offline_grid_thw"] for r in req]:
                raise ValueError(f"observed grids differ in {p}")
            grids+=len(actual)
        for r in req:
            k=r["sample_id"]
            item=records[k]
            if r["request_sha256"] not in bodies:
                raw=(ROOT/r["request_path"]).read_bytes()
                body=json.loads(raw)
                image=body["messages"][0]["content"][0]
                head, data=image["image_url"]["url"].split(",",1)
                if head!="data:"+item["mime"]+";base64" or digest(base64.b64decode(data,validate=True))!=item["image_sha256"]:
                    raise ValueError(f"archived image mismatch: {k}")
                expected={"model":contract["alias"],"messages":message(item["question"],contract,image),
                          **contract["generation"],"stream":True,"stream_options":{"include_usage":True}}
                if digest(raw)!=r["request_sha256"] or expected!=body:
                    raise ValueError(f"archived HTTP contract mismatch: {k}")
                bodies.add(r["request_sha256"])
            end=r["t_ready"] if r["t_ready"] is not None else r["t_failure"]
            if end<r["t_submit"]:
                raise ValueError(f"terminal clock invalid: {k}")
            if r["status"]=="completed":
                times=[r[t] for t in ("t_submit","t_first_content","t_response_end","t_ready")]
                if times!=sorted(times) or r["prompt_tokens"]!=r["offline_prompt_tokens"]:
                    raise ValueError(f"invalid stream accounting: {k}")
                frames=[line[5:].strip() for line in (ROOT/r["raw_sse_path"]).read_bytes().splitlines() if line.startswith(b"data:")]
                if frames[-1]!=b"[DONE]":
                    raise ValueError(f"missing stream terminator: {k}")
                text="".join(c.get("delta",{}).get("content") or "" for data in frames[:-1] for c in json.loads(data).get("choices",[]))
                if text.encode()!=(ROOT/r["raw_text_path"]).read_bytes() or text.strip()!=r["answer"]:
                    raise ValueError(f"raw response mismatch: {k}")
            totals[proto["stage"]]+=1
    result={**inputs,"verified_unique_bodies":len(bodies),"verified_measured_submissions":dict(totals),
            "observed_grids_matching_offline":grids}
    write(ART/"analysis/evidence-check.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
