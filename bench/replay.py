import asyncio
import json
import time
from pathlib import Path

import httpx

from .files import ART, DATA, atomic, digest, file_hash, jsonl, keyed, rel, rows, write
from .inputs import body_for


def preload(manifest, cfg):
    offline = keyed(rows(DATA / "input_metadata.jsonl"))
    prepared = []
    for r in manifest:
        key = r["sample_id"]
        meta = offline[key]
        body, costs = body_for(r, cfg["contract"])
        sha = digest(body)
        if sha != meta["request_sha256"]:
            raise ValueError(f"request differs from frozen bytes: {key}")
        path = ART / "bodies" / (sha + ".json")
        if not path.exists():
            atomic(path, body)
        elif file_hash(path) != sha:
            raise ValueError(f"corrupt archived request {sha}")
        grid = meta[cfg["variant"]]
        prepared.append((body, {"sample_id": key, "source_group": r["source_group"],
            "packaged_index": r["packaged_index"], "image_row_index": r["image_row_index"],
            "image_sha256": r["image_sha256"], "question_sha256": r["question_sha256"],
            "request_sha256": sha, "request_path": rel(path), "original_size": [r["width"], r["height"]],
            "processed_size": grid["processed_size"], "offline_grid_thw": grid["grid_thw"],
            "offline_visual_tokens": grid["visual_tokens"], "offline_prompt_tokens": grid["prompt_tokens"],
            "offline_provenance": meta["offline_provenance"], "output_cap": cfg["contract"]["generation"]["max_tokens"],
            "configuration": cfg["condition"], "repetition": cfg["repetition"], **costs}))
    return prepared


async def request(client, base, body, record, raw, timeout):
    parts, done = [], False
    record.update(t_first_content=None, t_response_end=None, t_ready=None, t_failure=None,
                  finish_reason=None, prompt_tokens=None, output_tokens=None, http_status=None, error=None)

    def event(line):
        nonlocal done
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            return
        message = json.loads(data)
        if "error" in message:
            raise ValueError(str(message["error"]))
        if message.get("metrics"):
            record["server_metrics"] = message["metrics"]
        if message.get("usage"):
            record["prompt_tokens"] = message["usage"]["prompt_tokens"]
            record["output_tokens"] = message["usage"]["completion_tokens"]
        for choice in message.get("choices", []):
            content = choice.get("delta", {}).get("content")
            if content:
                if record["t_first_content"] is None:
                    record["t_first_content"] = time.perf_counter_ns()
                parts.append(content)
            if choice.get("finish_reason") is not None:
                record["finish_reason"] = choice["finish_reason"]

    record["t_submit"] = time.perf_counter_ns()
    try:
        async with asyncio.timeout(timeout):
            async with client.stream("POST", base + "/v1/chat/completions", content=body,
                                     headers={"Content-Type": "application/json"}) as response:
                record["http_status"] = response.status_code
                pending = b""
                async for chunk in response.aiter_bytes():
                    raw.extend(chunk)
                    if response.is_success:
                        lines = (pending + chunk).split(b"\n")
                        pending = lines.pop()
                        for line in lines:
                            event(line)
                if response.is_success and pending:
                    event(pending)
                record["t_response_end"] = time.perf_counter_ns()
                response.raise_for_status()
        if not done or record["finish_reason"] not in ("stop", "length"):
            raise ValueError("incomplete SSE stream or unexpected finish reason")
        if record["prompt_tokens"] is None or record["output_tokens"] is None:
            raise ValueError("stream omitted final usage")
        answer = "".join(parts).strip()
        if record["finish_reason"] == "length":
            record["status"] = "truncated"
        elif not answer:
            record["status"] = "empty"
        else:
            record["status"] = "completed"
        record["answer"] = answer
        if record["status"] == "completed":
            record["t_ready"] = time.perf_counter_ns()
        else:
            record["t_failure"] = time.perf_counter_ns()
    except (Exception, asyncio.CancelledError) as exc:
        record.update(answer="".join(parts).strip(), status="failed", error=f"{type(exc).__name__}: {exc}")
        record["t_failure"] = time.perf_counter_ns()
        if isinstance(exc, asyncio.CancelledError):
            raise
    finally:
        record["raw_content"] = "".join(parts)


async def workload(base, prepared, path, concurrency, timeout):
    path.mkdir(parents=True, exist_ok=False)
    raw_dir = path / "raw"
    raw_dir.mkdir()
    jsonl(path / "expected.jsonl", [meta for _, meta in prepared])
    iterator = iter(prepared)
    observed = []
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(trust_env=False, timeout=None, limits=limits) as client:
        async def slot():
            for body, meta in iterator:
                record = dict(meta)
                raw = bytearray()
                observed.append((record, raw))
                await request(client, base, body, record, raw, timeout)
        tasks = [asyncio.create_task(slot()) for _ in range(concurrency)]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # Slot release happens in slot() above. All disk writes and scoring
            # are outside the first-submission to last-terminal interval.
            for record, raw in observed:
                key = record["sample_id"]
                wire = raw_dir / f"{key}.sse"
                text = raw_dir / f"{key}.txt"
                atomic(wire, raw)
                atomic(text, record.pop("raw_content", "").encode())
                record.update(raw_sse_path=rel(wire), raw_text_path=rel(text), prediction_path=rel(path / "answers.jsonl"))
            records = [r for r, _ in observed]
            jsonl(path / "answers.jsonl", [{"sample_id": r["sample_id"], "answer": r.get("answer")} for r in records])
            jsonl(path / "requests.jsonl", records)
    return records
