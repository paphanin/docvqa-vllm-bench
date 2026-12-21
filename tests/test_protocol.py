import asyncio
import json
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path

import httpx

from bench.analysis import paired_scores, summarize
from bench.replay import request
from bench.score import sanity, score


class Frames(httpx.AsyncByteStream):
    def __init__(self, frames):
        self.frames = frames

    async def __aiter__(self):
        for f in self.frames:
            yield f


class Protocol(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"),"WSL/Linux process groups")
    def test_loopback_ownership_and_cleanup(self):
        from bench.server import assert_owned, stop_owned
        script=("import socket,time; s=socket.socket(); s.bind(('127.0.0.1',0)); "
                "s.listen(); print(s.getsockname()[1],flush=True); time.sleep(60)")
        processes=[]
        with tempfile.TemporaryDirectory() as tmp:
            try:
                for i in range(2):
                    p=subprocess.Popen([sys.executable,"-c",script],start_new_session=True,stdout=subprocess.PIPE,text=True)
                    processes.append((p,int(p.stdout.readline())))
                    p.stdout.close()
                (owned,port),(other,port2)=processes
                self.assertEqual(assert_owned(owned,port),owned.pid)
                with self.assertRaises(RuntimeError):
                    assert_owned(owned,port2)
                stop_owned(owned,Path(tmp)/"owned")
                self.assertIsNone(other.poll())
                self.assertEqual(assert_owned(other,port2),other.pid)
            finally:
                for i,(p,_) in enumerate(processes):
                    if p.poll() is None:
                        stop_owned(p,Path(tmp)/str(i))
    def test_scoring(self):
        self.assertEqual(len(sanity()["cases"]), 14)

    def stream(self, finish="stop", done=True, content=" X ", status=200):
        events = [{"choices":[{"delta":{"role":"assistant"},"finish_reason":None}]},
                  {"choices":[{"delta":{"content":content},"finish_reason":None}]},
                  {"choices":[{"delta":{},"finish_reason":finish}]},
                  {"choices":[],"usage":{"prompt_tokens":27,"completion_tokens":2}}]
        body = b"".join(b"data: "+json.dumps(e).encode()+b"\r\n\r\n" for e in events)
        body += b"data: [DONE]\n\n" if done else b""
        raw = bytearray()
        rec = {"sample_id":"x"}
        async def go():
            chunks = Frames([body[:11],body[11:21],body[21:]])
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req:httpx.Response(status,stream=chunks))) as client:
                await request(client,"http://127.0.0.1",b"{}",rec,raw,1)
        asyncio.run(go())
        self.assertEqual(bytes(raw),body)
        return rec

    def test_stream_boundaries(self):
        r = self.stream()
        self.assertEqual(r["answer"],"X")
        self.assertEqual(r["raw_content"]," X ")
        self.assertEqual(r["status"],"completed")
        times = [r[k] for k in ("t_submit","t_first_content","t_response_end","t_ready")]
        self.assertEqual(times,sorted(times))

    def test_incomplete_streams(self):
        for r, expected in [(self.stream(done=False),"failed"),(self.stream(finish="length"),"truncated"),
                            (self.stream(content=" "),"empty"),(self.stream(status=503),"failed")]:
            self.assertEqual(r["status"],expected)
            self.assertGreaterEqual(r["t_failure"],r["t_submit"])
            self.assertIsNone(r["t_ready"])

    def test_fixed_denominator_and_makespan(self):
        a = self.stream()
        b = self.stream(finish="length")
        b["sample_id"]="y"
        outcomes = score([{"sample_id":k,"answers":["X"]} for k in "xyz"],[b,a])
        summary = summarize([a,b],outcomes)
        self.assertAlmostEqual(summary["outcome_anls"],1/3)
        self.assertEqual(summary["truncations"],1)
        self.assertEqual(summary["missing"],1)
        self.assertAlmostEqual(summary["completed_per_s"],1e9/(b["t_failure"]-a["t_submit"]))

    def test_repetitions_clustered(self):
        e = [{"sample_id":"x","source_group":"doc","outcome_em":1,"outcome_anls":1}]
        loss = [{**e[0],"outcome_em":0,"outcome_anls":0}]
        pairs,ci = paired_scores([e,e,e],[e,loss,e])
        self.assertEqual(ci["unique_pages"],1)
        self.assertAlmostEqual(ci["mean_delta_anls"],-1/3)
        self.assertEqual(pairs[0]["em_losses"],[2])
